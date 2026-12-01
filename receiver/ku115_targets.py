"""KU115 target records and physical channel admission from send_target.py."""
import struct

MSG_TYPE_WIDE = 0x01
MSG_TYPE_NARROW = 0x02
SYNC_WORD = 0x1ACF_FC1D
TARGET_MSG_LEN = 13
RECORD_BYTES = 32
MAX_BATCH_RECORDS = 130

FS_HZ = 409_600_000
HALF_FS_HZ = FS_HZ // 2
CH_STEP_HZ = 12_800_000
SHIFT0_HZ = -6_400_000
WB_MAX_TARGETS = 2
NB_MAX_TARGETS = 126
NB_LEGACY_MAX_TARGETS = 128
UINT32_MAX = 0xFFFF_FFFF

#硬件重采样、抗混叠通带与总速率准入边界常量
NB_MIN_BW_HZ = 6_250
NB_MAX_BW_HZ = 5_000_000
NB_MIN_SAMPLE_RATE_HZ = 6_250
NB_MAX_SAMPLE_RATE_HZ = 5_000_000
NB_UNIT_OUTPUT_RATE_HZ = 40_000_000
NB_TOTAL_OUTPUT_RATE_HZ = 350_000_000
WB_MIN_BW_HZ = 5_000_000
WB_MAX_BW_HZ = 62_500_000
C2H_DEFAULT_BLOCK_BYTES = 4 * 1024 * 1024

TYPE_TO_MODE = {MSG_TYPE_WIDE: "wide", MSG_TYPE_NARROW: "narrow"}
MODE_TO_TYPE = {value: key for key, value in TYPE_TO_MODE.items()}


def wrap_baseband_hz(freq_hz):
    """将频率折叠回[-Fs/2,+Fs/2)数字基带区间。"""
    wrapped = (int(freq_hz) + HALF_FS_HZ) % FS_HZ - HALF_FS_HZ
    return wrapped


def calc_wb_decim_shift(bandwidth_hz):
    """根据宽带目标带宽返回2的幂次半带抽取级数。"""
    bw = int(bandwidth_hz)
    if bw <= 0:
        return 0
    if bw <= 3_200_000:
        return 6
    if bw <= 6_400_000:
        return 5
    if bw <= 12_800_000:
        return 4
    if bw <= 25_600_000:
        return 3
    if bw <= 51_200_000:
        return 2
    if bw <= 102_400_000:
        return 1
    return 0


def calc_wb_output_rate_hz(bandwidth_hz):
    """计算宽带目标对应的硬件实际输出复采样率（Hz）。"""
    bw = int(bandwidth_hz)
    if bw <= 0:
        return 0
    return FS_HZ >> calc_wb_decim_shift(bw)


def calc_nb_rate_profile(sample_rate_hz, bandwidth_hz):
    """按硬件有理数重采样与半带抽取规则计算窄带速率配置并校验抗混叠通带。"""
    fs_req = int(sample_rate_hz)
    bw = int(bandwidth_hz)
    if not (NB_MIN_SAMPLE_RATE_HZ <= fs_req <= NB_MAX_SAMPLE_RATE_HZ):
        raise ValueError(
            "narrow sample_rate_hz=%d非法；重采样要求%d..%d Hz（实际输出Fout=4*sample_rate_hz=%d..%d Hz）"
            % (
                fs_req,
                NB_MIN_SAMPLE_RATE_HZ,
                NB_MAX_SAMPLE_RATE_HZ,
                4 * NB_MIN_SAMPLE_RATE_HZ,
                4 * NB_MAX_SAMPLE_RATE_HZ,
            )
        )
    output_rate_hz = fs_req * 4
    denominator = output_rate_hz
    halfband_stages = 0
    while denominator <= 6_400_000:
        denominator <<= 1
        halfband_stages += 1
    numerator = 209_715_200_000  #等于12800000乘16384
    quotient, remainder = divmod(numerator, denominator)
    if halfband_stages > 9 or quotient > 0xFFFF or remainder > 0xFFFF_FFFF:
        raise ValueError(
            "narrow sample_rate_hz=%d超出有理数重采样器分频范围" % fs_req
        )
    if denominator >= 12_800_000:
        coeff_bank, passband_scaled = 4, 10_240_000
    elif denominator >= 11_200_000:
        coeff_bank, passband_scaled = 3, 8_640_000
    elif denominator >= 9_600_000:
        coeff_bank, passband_scaled = 2, 7_040_000
    elif denominator >= 8_000_000:
        coeff_bank, passband_scaled = 1, 5_440_000
    else:
        coeff_bank, passband_scaled = 0, 3_840_000

    max_bw = min(NB_MAX_BW_HZ, passband_scaled >> halfband_stages)
    if not (NB_MIN_BW_HZ <= bw <= NB_MAX_BW_HZ):
        raise ValueError(
            "narrow bandwidth_hz=%d非法；允许%d..%d Hz"
            % (bw, NB_MIN_BW_HZ, NB_MAX_BW_HZ)
        )
    if (bw << halfband_stages) > passband_scaled:
        raise ValueError(
            "narrow bandwidth_hz=%d超出当前sample_rate_hz=%d（Fout=%d Hz）的抗混叠保护通带上限%d Hz；"
            "请减小bandwidth_hz或增大sample_rate_hz（建议sample_rate_hz >= bandwidth_hz）"
            % (bw, fs_req, output_rate_hz, max_bw)
        )
    return {
        "sample_rate_hz": fs_req,
        "output_rate_hz": output_rate_hz,
        "denominator": denominator,
        "halfband_stages": halfband_stages,
        "coeff_bank": coeff_bank,
        "step_q14": quotient,
        "step_rem": remainder,
        "max_bandwidth_hz": max_bw,
    }


def calc_nb_coarse_channel(center_hz):
    """模拟硬件64步粗通道扫描，选出残余频偏最小的主通道或移频通道。"""
    fc = int(center_hz)
    best_abs = None
    best_index = 0
    best_residual = 0
    best_center = 0
    scan_center = 0
    for idx in range(64):
        raw_diff = fc - scan_center
        if raw_diff >= HALF_FS_HZ:
            wrap_diff = raw_diff - FS_HZ
        elif raw_diff < -HALF_FS_HZ:
            wrap_diff = raw_diff + FS_HZ
        else:
            wrap_diff = raw_diff
        abs_wrap = abs(wrap_diff)
        if best_abs is None or abs_wrap < best_abs:
            best_abs = abs_wrap
            best_index = idx
            best_residual = wrap_diff
            best_center = scan_center
        if idx < 63:
            next_idx = idx + 1
            if next_idx == 32:
                scan_center = SHIFT0_HZ
            else:
                scan_center = scan_center + CH_STEP_HZ
            if scan_center >= HALF_FS_HZ:
                scan_center -= FS_HZ
            elif scan_center < -HALF_FS_HZ:
                scan_center += FS_HZ
    return {
        "coarse_index": best_index,
        "branch": "shift" if best_index >= 32 else "main",
        "branch_channel": best_index - 32 if best_index >= 32 else best_index,
        "coarse_center_hz": best_center,
        "residual_hz": best_residual,
    }


def predict_ddc_batch_plan(records, block_bytes=C2H_DEFAULT_BLOCK_BYTES):
    """模拟整批目标的硬件准入判定、单元速率分配及C2H通道映射结果。"""
    unit_output_sum = [0] * 16
    total_nb_output_sum = 0
    nb_seen_slots = {}
    wb_seen_slots = {}
    entries = []
    nb_rejected = 0
    wb_rejected = 0

    for record_index, item in enumerate(records):
        if is_canonical_empty(item):
            continue
        mode = normalize_target_type(item["target_type"])
        fc = int(item["center_hz"])
        bw = int(item["bandwidth_hz"])
        fs_req = int(item["sample_rate_hz"])
        seq = int(item["sequence"])

        if mode == "wide":
            if not (WB_MIN_BW_HZ <= bw <= WB_MAX_BW_HZ):
                wb_rejected += 1
                entries.append({
                    "record_index": record_index,
                    "target_type": "wide",
                    "sequence": seq,
                    "center_hz": fc,
                    "bandwidth_hz": bw,
                    "sample_rate_hz": fs_req,
                    "accepted": False,
                    "reject_reason": "wb_bandwidth_out_of_range",
                })
                continue
            key = (fc, bw)
            if key in wb_seen_slots.values():
                wb_rejected += 1
                entries.append({
                    "record_index": record_index,
                    "target_type": "wide",
                    "sequence": seq,
                    "center_hz": fc,
                    "bandwidth_hz": bw,
                    "sample_rate_hz": fs_req,
                    "accepted": False,
                    "reject_reason": "duplicate_wb_identity",
                })
                continue
            if 0 not in wb_seen_slots:
                wb_slot = 0
            elif 1 not in wb_seen_slots:
                wb_slot = 1
            else:
                wb_rejected += 1
                entries.append({
                    "record_index": record_index,
                    "target_type": "wide",
                    "sequence": seq,
                    "center_hz": fc,
                    "bandwidth_hz": bw,
                    "sample_rate_hz": fs_req,
                    "accepted": False,
                    "reject_reason": "wb_capacity_full",
                })
                continue
            wb_seen_slots[wb_slot] = key
            out_rate = calc_wb_output_rate_hz(bw)
            c2h_channel = 126 + wb_slot
            entries.append({
                "record_index": record_index,
                "target_type": "wide",
                "sequence": seq,
                "center_hz": fc,
                "bandwidth_hz": bw,
                "sample_rate_hz": fs_req,
                "accepted": True,
                "slot": wb_slot,
                "c2h_channel": c2h_channel,
                "output_rate_hz": out_rate,
                "decim_shift": calc_wb_decim_shift(bw),
                "frame_seconds": float(block_bytes) / (4.0 * out_rate),
            })
        else:
            try:
                profile = calc_nb_rate_profile(fs_req, bw)
            except ValueError as exc:
                nb_rejected += 1
                entries.append({
                    "record_index": record_index,
                    "target_type": "narrow",
                    "sequence": seq,
                    "center_hz": fc,
                    "bandwidth_hz": bw,
                    "sample_rate_hz": fs_req,
                    "accepted": False,
                    "reject_reason": str(exc),
                })
                continue
            out_rate = profile["output_rate_hz"]
            key = (fc, bw)
            if key in nb_seen_slots.values():
                nb_rejected += 1
                entries.append({
                    "record_index": record_index,
                    "target_type": "narrow",
                    "sequence": seq,
                    "center_hz": fc,
                    "bandwidth_hz": bw,
                    "sample_rate_hz": fs_req,
                    "accepted": False,
                    "reject_reason": "duplicate_nb_identity",
                })
                continue
            free_slot = None
            best_unit_sum = None
            for slot in range(NB_MAX_TARGETS):
                if slot in nb_seen_slots:
                    continue
                unit = slot >> 3
                unit_sum = unit_output_sum[unit]
                if unit_sum + out_rate <= NB_UNIT_OUTPUT_RATE_HZ:
                    if free_slot is None or unit_sum < best_unit_sum:
                        free_slot = slot
                        best_unit_sum = unit_sum
            if free_slot is None:
                nb_rejected += 1
                entries.append({
                    "record_index": record_index,
                    "target_type": "narrow",
                    "sequence": seq,
                    "center_hz": fc,
                    "bandwidth_hz": bw,
                    "sample_rate_hz": fs_req,
                    "accepted": False,
                    "reject_reason": "nb_slot_or_unit_40msps_full",
                })
                continue
            coarse = calc_nb_coarse_channel(fc)
            fit_ok = (bw <= CH_STEP_HZ) and (2 * abs(coarse["residual_hz"]) + bw <= CH_STEP_HZ)
            unit = free_slot >> 3
            budget_ok = (
                (unit_output_sum[unit] + out_rate <= NB_UNIT_OUTPUT_RATE_HZ)
                and (total_nb_output_sum + out_rate <= NB_TOTAL_OUTPUT_RATE_HZ)
            )
            if not fit_ok or not budget_ok:
                nb_rejected += 1
                entries.append({
                    "record_index": record_index,
                    "target_type": "narrow",
                    "sequence": seq,
                    "center_hz": fc,
                    "bandwidth_hz": bw,
                    "sample_rate_hz": fs_req,
                    "accepted": False,
                    "reject_reason": "nb_coarse_fit_failed" if not fit_ok else "nb_total_350msps_exceeded",
                })
                continue
            nb_seen_slots[free_slot] = key
            unit_output_sum[unit] += out_rate
            total_nb_output_sum += out_rate
            entries.append({
                "record_index": record_index,
                "target_type": "narrow",
                "sequence": seq,
                "center_hz": fc,
                "bandwidth_hz": bw,
                "sample_rate_hz": fs_req,
                "accepted": True,
                "slot": free_slot,
                "unit": unit,
                "c2h_channel": free_slot,
                "output_rate_hz": out_rate,
                "halfband_stages": profile["halfband_stages"],
                "coeff_bank": profile["coeff_bank"],
                "max_bandwidth_hz": profile["max_bandwidth_hz"],
                "coarse_channel": coarse["coarse_index"],
                "branch": coarse["branch"],
                "branch_channel": coarse["branch_channel"],
                "coarse_center_hz": coarse["coarse_center_hz"],
                "residual_hz": coarse["residual_hz"],
                "frame_seconds": float(block_bytes) / (4.0 * out_rate),
            })

    accepted_entries = [item for item in entries if item["accepted"]]
    gate_seconds = max((item["frame_seconds"] for item in accepted_entries), default=0.0)
    return {
        "entries": entries,
        "accepted": accepted_entries,
        "nb_accepted": sum(1 for item in accepted_entries if item["target_type"] == "narrow"),
        "wb_accepted": sum(1 for item in accepted_entries if item["target_type"] == "wide"),
        "nb_rejected": nb_rejected,
        "wb_rejected": wb_rejected,
        "nb_total_output_rate_hz": total_nb_output_sum,
        "unit_output_rate_hz": unit_output_sum,
        "gate_4mib_seconds": gate_seconds,
    }




def normalize_target_type(value):
    text = str(value).strip().lower()
    aliases = {
        "wide": "wide",
        "wb": "wide",
        "0x01": "wide",
        "1": "wide",
        "narrow": "narrow",
        "nb": "narrow",
        "0x02": "narrow",
        "2": "narrow",
    }
    try:
        return aliases[text]
    except KeyError as exc:
        raise ValueError(
            "target_type=%r非法；只接受wide/0x01或narrow/0x02" % value
        ) from exc


def validate_target(
    mode,
    center_hz,
    bandwidth_hz,
    sample_rate_hz,
    allow_zero_bw=False,
):
    mode = normalize_target_type(mode)
    center_hz = int(center_hz)
    bandwidth_hz = int(bandwidth_hz)
    sample_rate_hz = int(sample_rate_hz)
    if not (-HALF_FS_HZ <= center_hz < HALF_FS_HZ):
        raise ValueError(
            "center_freq_hz=%d超出数字基带范围[%d, %d) Hz"
            % (center_hz, -HALF_FS_HZ, HALF_FS_HZ)
        )
    if allow_zero_bw and bandwidth_hz == 0:
        if center_hz != 0 or sample_rate_hz != 0:
            raise ValueError("空批标记的center/sample_rate必须同时为0")
        return
    if mode == "narrow":
        calc_nb_rate_profile(sample_rate_hz, bandwidth_hz)
        coarse = calc_nb_coarse_channel(center_hz)
        if 2 * abs(coarse["residual_hz"]) + bandwidth_hz > CH_STEP_HZ:
            raise ValueError(
                "narrow目标(center=%d, bw=%d)跨出12.8 MHz PFB子带边界(residual=%d Hz)"
                % (center_hz, bandwidth_hz, coarse["residual_hz"])
            )
    else:
        if not (WB_MIN_BW_HZ <= bandwidth_hz <= WB_MAX_BW_HZ):
            raise ValueError(
                "wide bandwidth_hz=%d非法；宽带要求%d..%d Hz（5 MHz ~ 62.5 MHz）"
                % (bandwidth_hz, WB_MIN_BW_HZ, WB_MAX_BW_HZ)
            )
        if not (1 <= sample_rate_hz <= UINT32_MAX):
            raise ValueError(
                "wide sample_rate_hz=%d非法；允许1..%d Hz"
                % (sample_rate_hz, UINT32_MAX)
            )


def make_target(mode, sequence, center_hz, bandwidth_hz, sample_rate_hz):
    mode = normalize_target_type(mode)
    sequence = int(sequence)
    if not 0 <= sequence <= 0xFF:
        raise ValueError("sequence=%d超出uint8范围" % sequence)
    validate_target(mode, center_hz, bandwidth_hz, sample_rate_hz)
    return {
        "target_type": mode,
        "sequence": sequence,
        "center_hz": int(center_hz),
        "bandwidth_hz": int(bandwidth_hz),
        "sample_rate_hz": int(sample_rate_hz),
    }


def canonical_empty_target():
    return {
        "target_type": "narrow",
        "sequence": 0,
        "center_hz": 0,
        "bandwidth_hz": 0,
        "sample_rate_hz": 0,
    }


def is_canonical_empty(target):
    return (
        normalize_target_type(target["target_type"]) == "narrow"
        and int(target["sequence"]) == 0
        and int(target["center_hz"]) == 0
        and int(target["bandwidth_hz"]) == 0
        and int(target["sample_rate_hz"]) == 0
    )


def build_record(mode, sequence, center_hz, bandwidth_hz, sample_rate_hz):
    """构造一条32B记录；保留原脚本公共入口。"""

    mode = normalize_target_type(mode)
    allow_empty = (
        int(sequence) == 0
        and int(center_hz) == 0
        and int(bandwidth_hz) == 0
        and int(sample_rate_hz) == 0
    )
    validate_target(
        mode,
        center_hz,
        bandwidth_hz,
        sample_rate_hz,
        allow_zero_bw=allow_empty,
    )
    if not 0 <= int(sequence) <= 0xFF:
        raise ValueError("sequence=%d超出uint8范围" % int(sequence))
    record = bytearray(RECORD_BYTES)
    struct.pack_into("<I", record, 0, SYNC_WORD)
    record[4] = MODE_TO_TYPE[mode]
    struct.pack_into("<I", record, 5, TARGET_MSG_LEN)
    record[9] = int(sequence)
    struct.pack_into("<i", record, 10, int(center_hz))
    struct.pack_into("<I", record, 14, int(bandwidth_hz))
    struct.pack_into("<I", record, 18, int(sample_rate_hz))
    return bytes(record)


def target_to_record(target):
    return build_record(
        target["target_type"],
        target["sequence"],
        target["center_hz"],
        target["bandwidth_hz"],
        target["sample_rate_hz"],
    )




def validate_batch(records):
    if not 1 <= len(records) <= MAX_BATCH_RECORDS:
        raise ValueError(
            "一个PC_Result批次要求1..%d条记录，当前=%d"
            % (MAX_BATCH_RECORDS, len(records))
        )
    empty = [item for item in records if is_canonical_empty(item)]
    if empty and (len(records) != 1 or len(empty) != 1):
        raise ValueError("canonical empty marker只能作为整个批次唯一记录")
    for item in records:
        if int(item["bandwidth_hz"]) == 0 and not is_canonical_empty(item):
            raise ValueError("普通目标禁止bandwidth=0")


def build_batch(records):
    validate_batch(records)
    return b"".join(target_to_record(item) for item in records)
