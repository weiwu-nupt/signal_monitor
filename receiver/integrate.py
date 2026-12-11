"""固定频点监测主界面：频谱、瀑布图与接收机参数。"""

from __future__ import annotations

import sys
from PyQt6 import QtCore, QtGui, QtWidgets

from .controller import ReceiverController, RxMode
from .mode_pages import FFMPage
from .rx_config import RxConfig
from .rx_dialog import FpgaUdpDialog, ReceiverConfigDialog
from .theme import APP_STYLE


class ReceiverPagesManager(QtCore.QObject):
    """管理唯一的 FFM 页面、连接菜单和接收机状态。"""

    def __init__(self, main_window: QtWidgets.QMainWindow,
                 stack: QtWidgets.QStackedWidget,
                 controller: ReceiverController):
        super().__init__(main_window)
        self.win = main_window
        self.stack = stack
        self.controller = controller
        self.cfg = RxConfig.load()

        # 创建各模式页 (PSCAN/FPSCAN 共用)
        self.pages = {}        # RxMode -> page widget
        self._stack_index = {} # RxMode -> stack index
        self._create_pages()

        # 状态栏连接指示
        self._build_status_bar()
        # 菜单
        self._build_menus()

        # controller 状态 -> UI
        controller.connectedChanged.connect(self._on_connected)
        controller.runningChanged.connect(self._on_running)
        controller.statusMessage.connect(self._on_status_msg)
        controller.errorOccurred.connect(lambda s: self._flash_status("⚠ " + s))
        controller.modeChanged.connect(
            lambda m: self._flash_status("已应用接收机配置"))

        self._on_connected(False)

    def _create_pages(self):
        page = FFMPage(self.controller)
        self.pages[RxMode.FFM] = page
        self._stack_index[RxMode.FFM] = self.stack.addWidget(page)
        self.stack.setCurrentWidget(page)

    # -------- 状态栏 --------

    def _build_status_bar(self):
        sb = self.win.statusBar()
        self.lbl_conn = QtWidgets.QLabel("● 未连接")
        self.lbl_conn.setStyleSheet("color:#ff5b5b; font-weight:bold;")
        self.lbl_target = QtWidgets.QLabel(
            f"{self.cfg.receiver_ip}:{self.cfg.tcp_port}")
        self.lbl_target.setStyleSheet("color:#8a96a5;")
        self.lbl_msg = QtWidgets.QLabel("")
        self.lbl_msg.setStyleSheet("color:#7fd4a0;")
        sb.addWidget(self.lbl_conn)
        sb.addWidget(self.lbl_target)
        sb.addWidget(self.lbl_msg, 1)

    # -------- 菜单 --------

    def _build_menus(self):
        mbar = self.win.menuBar()

        # 参数配置
        m_cfg = mbar.addMenu("参数配置")
        act_fpga = m_cfg.addAction("FPGA UDP 频谱…")
        act_fpga.triggered.connect(self._open_fpga_udp)
        act_rx = m_cfg.addAction("接收机配置...")
        act_rx.triggered.connect(self._open_cfg_dialog)
        act_database = m_cfg.addAction("PostgreSQL 数据库设置…")
        act_database.triggered.connect(self._open_database_settings)

        self.act_disconnect = m_cfg.addAction("断开接收机")
        self.act_disconnect.triggered.connect(self.controller.disconnect_receiver)

        self.history_page = None
        mbar.addAction("数据回放", self._show_history)

    def _show_receiver(self):
        self.stack.setCurrentWidget(self.pages[RxMode.FFM])

    def _show_history(self):
        if self.history_page is None:
            from .recognition_history import RecognitionHistoryPage
            self.history_page = RecognitionHistoryPage()
            self.history_page.return_to_monitor.connect(self._show_receiver)
            self.stack.addWidget(self.history_page)
        self.stack.setCurrentWidget(self.history_page)
        if not self.history_page.loaded:
            self.history_page.refresh()

    def _open_database_settings(self):
        from .database_settings import PostgreSQLSettingsDialog
        if PostgreSQLSettingsDialog(self.win).exec() == QtWidgets.QDialog.DialogCode.Accepted:
            if self.history_page is not None:
                self.history_page.shutdown()
                if self.stack.currentWidget() is self.history_page:
                    self.history_page.refresh()

    def shutdown(self):
        if self.history_page is not None:
            self.history_page.shutdown()

    def _open_cfg_dialog(self):
        dlg = ReceiverConfigDialog(self.cfg, self.win)
        if dlg.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            rx, local, port = dlg.values()
            self.lbl_target.setText(f"{rx}:{port}")
            self.controller.connect_receiver(rx, local, port)

    def _open_fpga_udp(self):
        endpoint = (self.cfg.receiver_ip, self.cfg.tcp_port)
        dialog = FpgaUdpDialog(self.win, receiver_endpoint=endpoint)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return
        board, listen, mask, tx_port = dialog.values()
        if self.controller.connect_fpga_udp(board, listen, receiver_endpoint=endpoint,
                                            mask=mask, board_tx_port=tx_port):
            self.lbl_target.setText(f"UDP {board[0]}:{board[1]} → 本机:{listen[1]}")
            self._show_receiver()
            self.pages[RxMode.FFM]._on_apply()

    # -------- 状态回调 --------

    def _on_connected(self, connected: bool):
        if connected:
            self.lbl_conn.setText("● 已连接")
            self.lbl_conn.setStyleSheet("color:#5bff8c; font-weight:bold;")
        else:
            self.lbl_conn.setText("● 未连接")
            self.lbl_conn.setStyleSheet("color:#ff5b5b; font-weight:bold;")
        self.act_disconnect.setEnabled(connected)
        for page in set(self.pages.values()):
            page.set_enabled_actions(connected)

    def _on_running(self, running: bool):
        for page in set(self.pages.values()):
            page.btn_apply.setEnabled(self.controller.is_connected())
            page.btn_pause.setEnabled(running)
            page.btn_stop.setEnabled(running)
            if not running:
                page._set_display_paused(False)

    def _on_status_msg(self, msg: str):
        self._flash_status(msg)

    def _flash_status(self, msg: str):
        ts = QtCore.QTime.currentTime().toString("HH:mm:ss")
        self.lbl_msg.setText(f"{ts}  {msg}")


# ============================================================
# A) 挂到现有主窗口
# ============================================================

def attach_receiver_pages(main_window, fpga_widget=None,
                          controller: ReceiverController = None):
    """安装唯一的 FFM 页面，并保留宿主提供的旧部件供后台使用。"""
    controller = controller or ReceiverController(main_window)
    source = getattr(main_window, 'source', None)
    if source is not None and hasattr(source, 'set_bandwidth_filter'):
        controller.bind_recognition_source(source)
    previous = main_window.takeCentralWidget()
    if previous is not None:
        previous.setParent(main_window)
        previous.hide()
    stack = QtWidgets.QStackedWidget()
    main_window.setCentralWidget(stack)
    mgr = ReceiverPagesManager(main_window, stack, controller)
    main_window.receiver_manager = mgr
    return mgr


# ============================================================
# B) 独立运行
# ============================================================

class _StandaloneWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("接收机频谱监测")
        self.resize(1400, 860)
        self.setStyleSheet(APP_STYLE)

        import pyqtgraph as pg
        pg.setConfigOption("background", "#0e1116")
        pg.setConfigOption("foreground", "#d0d8e0")
        pg.setConfigOption("antialias", False)

        self.setFont(QtGui.QFont("Microsoft YaHei", 10))
        self.controller = ReceiverController(self)
        self._close_after_fpga = False
        self.mgr = attach_receiver_pages(self, controller=self.controller)

    def closeEvent(self, event):
        if self.controller.fpga_recognizing:
            event.ignore()
            if not self._close_after_fpga:
                self._close_after_fpga = True
                self.controller.runningChanged.connect(self._finish_close_after_fpga)
                self.controller.stop()
            return
        self.mgr.shutdown()
        self.controller.disconnect_receiver()
        super().closeEvent(event)

    def _finish_close_after_fpga(self, running):
        if not running:
            QtCore.QTimer.singleShot(0, self.close)


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = _StandaloneWindow()
    # Keep normal window chrome while using the complete available desktop.
    win.showMaximized()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
