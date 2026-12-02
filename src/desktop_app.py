"""Десктопное приложение PySide6 для экспериментов с резервуарной выборкой."""

from __future__ import annotations

import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from src.algorithms import DataSample
from src.database import DatabaseManager, ExperimentRecord
from src.exceptions import ReservoirAppError
from src.ml_evaluator import ExperimentResult, MLEvaluator


HELP_HTML = """
<h2>Руководство пользователя</h2>
<p>
Приложение предназначено для формирования обучающей подвыборки фиксированного размера <b>k</b>
из потока данных размера <b>N</b> за один проход с помощью алгоритмов резервуарной выборки
и последующей оценки качества модели классификации (<i>LogisticRegression</i>).
</p>

<h3>1. Быстрый старт (синтетический поток)</h3>
<ol>
    <li>Выберите алгоритм в поле <b>«Алгоритм выборки»</b>.</li>
    <li>Задайте <b>Размер потока (N)</b> и <b>Размер резервуара (k)</b> (должно выполняться условие <i>k &le; N</i>).</li>
    <li>Укажите <b>Долю минорного класса</b> (от 0.02 до 0.50) и <b>Random Seed</b> для воспроизводимости.</li>
    <li>Нажмите кнопку <b>«Запустить выборку и обучение»</b>.</li>
    <li>Изучите результат в таблице истории, вкладке превью подвыборки и на графиках.</li>
</ol>

<h3>2. Работа с собственным CSV-файлом</h3>
<ol>
    <li>Нажмите <b>«Выбрать CSV-файл»</b> (или меню <b>Файл &rarr; Загрузить CSV-поток...</b>).</li>
    <li>Укажите желаемый размер резервуара <b>k</b> и алгоритм выборки.</li>
    <li>Нажмите <b>«Запустить выборку и обучение»</b>. Программа автоматически читает файл построчно,
    откладывая 20% записей в тестовый набор.</li>
    <li>Чтобы вернуться к встроенному генератору, нажмите <b>«Вернуть синтетический поток»</b>.</li>
</ol>
<p><b>Требования к формату CSV:</b></p>
<ul>
    <li>Кодировка UTF-8, разделитель — запятая.</li>
    <li>Первая строка — заголовки столбцов (минимум 2 столбца).</li>
    <li>Все столбцы, кроме последнего — числовые признаки.</li>
    <li>Последний столбец — целочисленная метка класса (например, <code>0</code> и <code>1</code>; в выборке должно быть минимум 2 класса).</li>
</ul>

<h3>3. Описание алгоритмов</h3>
<ul>
    <li><b>Algorithm R (классический)</b> — базовый однопроходный алгоритм Виттера. Обеспечивает равную вероятность <i>k/N</i> для каждого элемента потока. Сложность: <i>O(N)</i> по времени, <i>O(k)</i> по памяти.</li>
    <li><b>Algorithm L (оптимальный с пропуском)</b> — ускоренный алгоритм с геометрическим пропуском элементов. Резко сокращает число обращений к генератору случайных чисел до <i>O(k(1 + log(N/k)))</i>.</li>
    <li><b>Stratified Reservoir (стратифицированный)</b> — поддерживает отдельные резервуары по классам и выравнивает баланс классов в итоговой обучающей подвыборке. Рекомендуется для несбалансированных потоков.</li>
</ul>

<h3>4. Вкладки и экспорт результатов</h3>
<ul>
    <li><b>История экспериментов</b> — все сохранённые в БД (PostgreSQL или SQLite) запуски, время выборки и метрики <i>Accuracy</i> и <i>F1-macro</i>.</li>
    <li><b>Обучающая подвыборка (превью)</b> — первые 200 записей, попавших в резервуар в последнем запуске.</li>
    <li><b>Графики анализа</b> — динамика метрик модели по запускам и сравнение баланса классов в исходном потоке и в подвыборке.</li>
    <li><b>Экспорт в CSV</b> — меню <b>Файл &rarr; Экспортировать подвыборку в CSV...</b> сохраняет последнюю сформированную обучающую подвыборку на диск.</li>
    <li><b>Лог активности</b> — журнал всех действий и сообщений об ошибках в нижней части окна.</li>
</ul>

<h3>5. Горячие клавиши</h3>
<ul>
    <li><b>F1</b> — открыть руководство пользователя.</li>
    <li><b>Ctrl+Q</b> — выход из приложения.</li>
</ul>
"""


class HelpDialog(QDialog):
    """Окно подробной справки с руководством пользователя."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Справка — Руководство пользователя")
        self.resize(700, 540)

        layout = QVBoxLayout(self)
        browser = QTextBrowser(self)
        browser.setReadOnly(True)
        browser.setHtml(HELP_HTML)
        layout.addWidget(browser)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        buttons.accepted.connect(self.accept)
        close_btn = buttons.button(QDialogButtonBox.StandardButton.Close)
        if close_btn is not None:
            close_btn.setText("Закрыть")
            close_btn.clicked.connect(self.close)
        layout.addWidget(buttons)


class AnalyticsCanvas(FigureCanvas):
    """Виджет Matplotlib для отображения динамики метрик и баланса классов."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        self.figure = Figure(figsize=(8, 4), dpi=100)
        super().__init__(self.figure)
        self.setParent(parent)
        self.ax_metrics = self.figure.add_subplot(1, 2, 1)
        self.ax_balance = self.figure.add_subplot(1, 2, 2)
        self.figure.tight_layout(pad=2.5)

    def update_charts(
        self,
        records: List[ExperimentRecord],
        latest_result: Optional[ExperimentResult] = None,
    ) -> None:
        self.ax_metrics.clear()
        self.ax_balance.clear()

        # Левый график: динамика Accuracy и F1-score по экспериментам
        if records:
            ordered = list(reversed(records[:20]))
            x_ids = [f"#{r.id}" for r in ordered]
            accs = [r.accuracy for r in ordered]
            f1s = [r.f1_score for r in ordered]

            self.ax_metrics.plot(x_ids, accs, marker="o", label="Accuracy")
            self.ax_metrics.plot(x_ids, f1s, marker="s", label="F1-macro")
            self.ax_metrics.set_ylim(0.0, 1.05)
            self.ax_metrics.set_title("Качество ML-модели по запускам")
            self.ax_metrics.set_xlabel("Запуск")
            self.ax_metrics.set_ylabel("Метрика")
            self.ax_metrics.tick_params(axis="x", rotation=45)
            self.ax_metrics.grid(True, linestyle="--", alpha=0.5)
            self.ax_metrics.legend()
        else:
            self.ax_metrics.text(0.5, 0.5, "Нет данных", ha="center", va="center")
            self.ax_metrics.set_title("Качество ML-модели по запускам")

        # Правый график: распределение классов (Поток vs Резервуар)
        stream_dist = None
        sample_dist = None
        if latest_result is not None:
            stream_dist = latest_result.stream_distribution
            sample_dist = latest_result.sample_distribution
        elif records:
            stream_dist = json.loads(records[0].stream_distribution_json)
            sample_dist = json.loads(records[0].sample_distribution_json)

        if stream_dist and sample_dist:
            classes = sorted(set(stream_dist.keys()) | set(sample_dist.keys()))
            total_stream = sum(stream_dist.values()) or 1
            total_sample = sum(sample_dist.values()) or 1
            stream_pct = [stream_dist.get(c, 0) / total_stream * 100 for c in classes]
            sample_pct = [sample_dist.get(c, 0) / total_sample * 100 for c in classes]

            x_pos = range(len(classes))
            width = 0.35
            self.ax_balance.bar(
                [p - width / 2 for p in x_pos], stream_pct, width, label="Поток (%)"
            )
            self.ax_balance.bar(
                [p + width / 2 for p in x_pos], sample_pct, width, label="Подвыборка (%)"
            )
            self.ax_balance.set_xticks(list(x_pos))
            self.ax_balance.set_xticklabels([f"Класс {c}" for c in classes])
            self.ax_balance.set_ylim(0, 105)
            self.ax_balance.set_ylabel("Доля, %")
            self.ax_balance.set_title("Баланс классов (последний запуск)")
            self.ax_balance.grid(True, axis="y", linestyle="--", alpha=0.5)
            self.ax_balance.legend()
        else:
            self.ax_balance.text(0.5, 0.5, "Нет данных", ha="center", va="center")
            self.ax_balance.set_title("Баланс классов")

        self.figure.tight_layout(pad=2.0)
        self.draw()


class ReservoirMainWindow(QMainWindow):
    """Главное окно десктопного приложения резервуарной выборки."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Резервуарная выборка для формирования обучающей подвыборки")
        self.resize(1180, 760)

        self.evaluator = MLEvaluator()
        self.db = DatabaseManager()
        self.csv_path: Optional[Path] = None
        self.last_subsample: List[DataSample] = []

        self._build_menu()
        self._build_ui()
        self._load_history()
        self._log(f"Приложение запущено. Активная БД: {self.db.backend_name}")

    def _build_menu(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("Файл")
        act_load_csv = QAction("Загрузить CSV-поток...", self)
        act_load_csv.triggered.connect(self._on_load_csv)
        file_menu.addAction(act_load_csv)

        act_export = QAction("Экспортировать подвыборку в CSV...", self)
        act_export.triggered.connect(self._on_export_subsample)
        file_menu.addAction(act_export)

        file_menu.addSeparator()
        act_exit = QAction("Выход", self)
        act_exit.setShortcut("Ctrl+Q")
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        help_menu = menu_bar.addMenu("Справка")
        act_help = QAction("Руководство пользователя", self)
        act_help.setShortcut("F1")
        act_help.triggered.connect(self._on_help)
        help_menu.addAction(act_help)

        help_menu.addSeparator()
        act_about = QAction("О программе", self)
        act_about.triggered.connect(self._on_about)
        help_menu.addAction(act_about)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)

        # Верхняя панель параметров
        params_group = QGroupBox("Параметры формирования обучающей подвыборки")
        params_outer = QHBoxLayout(params_group)

        form_left = QFormLayout()
        self.combo_algo = QComboBox()
        self.combo_algo.addItem("Algorithm R (классический)", "algorithm_r")
        self.combo_algo.addItem("Algorithm L (оптимальный с пропуском)", "algorithm_l")
        self.combo_algo.addItem("Stratified Reservoir (стратифицированный)", "stratified_r")
        form_left.addRow("Алгоритм выборки:", self.combo_algo)

        self.spin_stream = QSpinBox()
        self.spin_stream.setRange(50, 500_000)
        self.spin_stream.setSingleStep(1000)
        self.spin_stream.setValue(10_000)
        form_left.addRow("Размер потока (N):", self.spin_stream)

        self.spin_reservoir = QSpinBox()
        self.spin_reservoir.setRange(10, 50_000)
        self.spin_reservoir.setSingleStep(50)
        self.spin_reservoir.setValue(500)
        form_left.addRow("Размер резервуара (k):", self.spin_reservoir)

        form_right = QFormLayout()
        self.spin_minority = QDoubleSpinBox()
        self.spin_minority.setRange(0.02, 0.50)
        self.spin_minority.setSingleStep(0.05)
        self.spin_minority.setDecimals(2)
        self.spin_minority.setValue(0.15)
        form_right.addRow("Доля минорного класса:", self.spin_minority)

        self.spin_seed = QSpinBox()
        self.spin_seed.setRange(0, 999_999)
        self.spin_seed.setValue(42)
        form_right.addRow("Random Seed:", self.spin_seed)

        self.lbl_source = QLabel("Синтетический поток")
        self.lbl_source.setStyleSheet("font-weight: bold; color: #1b5e20;")
        form_right.addRow("Источник данных:", self.lbl_source)

        btn_layout = QVBoxLayout()
        self.btn_run = QPushButton("Запустить выборку и обучение")
        self.btn_run.setMinimumHeight(36)
        self.btn_run.clicked.connect(self._on_run_experiment)

        self.btn_csv = QPushButton("Выбрать CSV-файл")
        self.btn_csv.clicked.connect(self._on_load_csv)

        self.btn_reset_src = QPushButton("Вернуть синтетический поток")
        self.btn_reset_src.clicked.connect(self._on_reset_source)

        self.btn_clear = QPushButton("Очистить историю БД")
        self.btn_clear.clicked.connect(self._on_clear_history)

        btn_layout.addWidget(self.btn_run)
        btn_layout.addWidget(self.btn_csv)
        btn_layout.addWidget(self.btn_reset_src)
        btn_layout.addWidget(self.btn_clear)

        params_outer.addLayout(form_left, 2)
        params_outer.addLayout(form_right, 2)
        params_outer.addLayout(btn_layout, 1)
        root_layout.addWidget(params_group)

        # Строка сводных метрик
        stats_layout = QHBoxLayout()
        self.lbl_db_info = QLabel(f"БД: {self.db.backend_name}")
        self.lbl_total_runs = QLabel("Всего запусков: 0")
        self.lbl_last_metrics = QLabel("Последний запуск: —")
        stats_layout.addWidget(self.lbl_db_info)
        stats_layout.addWidget(self.lbl_total_runs)
        stats_layout.addWidget(self.lbl_last_metrics, 1)
        root_layout.addLayout(stats_layout)

        # Центральный разделитель: вкладки (таблицы + графики) и лог активности
        splitter = QSplitter(Qt.Orientation.Vertical)

        self.tabs = QTabWidget()

        # Вкладка 1: Таблица истории экспериментов
        self.table_history = QTableWidget(0, 9)
        self.table_history.setHorizontalHeaderLabels(
            [
                "ID",
                "Время (UTC)",
                "Алгоритм",
                "Источник",
                "Поток N",
                "Резервуар k",
                "Время (мс)",
                "Accuracy",
                "F1-macro",
            ]
        )
        self.table_history.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.table_history.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tabs.addTab(self.table_history, "История экспериментов")

        # Вкладка 2: Просмотр сформированной обучающей подвыборки
        self.table_subsample = QTableWidget(0, 0)
        self.table_subsample.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tabs.addTab(self.table_subsample, "Обучающая подвыборка (превью)")

        # Вкладка 3: Графики
        self.canvas = AnalyticsCanvas(self)
        self.tabs.addTab(self.canvas, "Графики анализа")

        splitter.addWidget(self.tabs)

        # Панель логирования активности
        log_group = QGroupBox("Лог активности")
        log_layout = QVBoxLayout(log_group)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(160)
        log_layout.addWidget(self.log_box)
        splitter.addWidget(log_group)

        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        root_layout.addWidget(splitter, 1)

    def _log(self, message: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_box.appendPlainText(f"[{ts}] {message}")

    def _on_load_csv(self) -> None:
        file_name, _ = QFileDialog.getOpenFileName(
            self, "Выберите CSV-файл с данными", "", "CSV Files (*.csv);;All Files (*)"
        )
        if file_name:
            self.csv_path = Path(file_name)
            self.lbl_source.setText(f"CSV: {self.csv_path.name}")
            self.spin_stream.setEnabled(False)
            self.spin_minority.setEnabled(False)
            self._log(f"Выбран внешний источник CSV: {self.csv_path}")

    def _on_reset_source(self) -> None:
        self.csv_path = None
        self.lbl_source.setText("Синтетический поток")
        self.spin_stream.setEnabled(True)
        self.spin_minority.setEnabled(True)
        self._log("Источник данных сброшен на синтетический поток.")

    def _on_run_experiment(self) -> None:
        algo = self.combo_algo.currentData()
        k = self.spin_reservoir.value()
        seed = self.spin_seed.value()

        try:
            self._log(f"Запуск выборки: алгоритм={algo}, k={k}, seed={seed}...")
            if self.csv_path is not None:
                result = self.evaluator.run_csv(
                    csv_path=self.csv_path,
                    algorithm=algo,
                    reservoir_size=k,
                    seed=seed,
                )
            else:
                n = self.spin_stream.value()
                ratio = self.spin_minority.value()
                result = self.evaluator.run_synthetic(
                    algorithm=algo,
                    stream_size=n,
                    reservoir_size=k,
                    minority_ratio=ratio,
                    seed=seed,
                )

            saved = self.db.save_experiment(result)
            self.last_subsample = result.subsample
            self._populate_subsample_table(result.subsample)
            self._load_history(latest_result=result)

            self.lbl_last_metrics.setText(
                f"Последний запуск (#{saved.id}): Accuracy={result.accuracy:.4f} | "
                f"F1={result.f1_score:.4f} | Время={result.sampling_time_ms:.2f} мс"
            )
            self._log(
                f"Готово (#{saved.id}): обработано N={result.stream_size}, выбрано k={result.reservoir_size}, "
                f"Accuracy={result.accuracy:.4f}, F1={result.f1_score:.4f}, баланс={result.sample_distribution}"
            )
        except ReservoirAppError as exc:
            self._log(f"ОШИБКА: {exc}")
            QMessageBox.warning(self, "Ошибка выполнения", str(exc))
        except Exception as exc:  # noqa: BLE001
            self._log(f"НЕПРЕДВИДЕННАЯ ОШИБКА: {exc}")
            QMessageBox.critical(self, "Критическая ошибка", str(exc))

    def _populate_subsample_table(self, subsample: List[DataSample]) -> None:
        preview = subsample[:200]
        if not preview:
            self.table_subsample.setRowCount(0)
            self.table_subsample.setColumnCount(0)
            return

        n_features = len(preview[0].features)
        headers = [f"Признак {i + 1}" for i in range(n_features)] + ["Класс (y)"]
        self.table_subsample.setColumnCount(len(headers))
        self.table_subsample.setHorizontalHeaderLabels(headers)
        self.table_subsample.setRowCount(len(preview))

        for row_idx, item in enumerate(preview):
            for col_idx, val in enumerate(item.features):
                self.table_subsample.setItem(row_idx, col_idx, QTableWidgetItem(str(val)))
            self.table_subsample.setItem(
                row_idx, n_features, QTableWidgetItem(str(item.label))
            )
        self.table_subsample.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )

    def _load_history(self, latest_result: Optional[ExperimentResult] = None) -> None:
        try:
            records = self.db.list_experiments()
        except ReservoirAppError as exc:
            self._log(f"Ошибка загрузки истории БД: {exc}")
            return

        self.table_history.setRowCount(len(records))
        for row_idx, rec in enumerate(records):
            values = [
                str(rec.id),
                rec.created_at.strftime("%Y-%m-%d %H:%M:%S") if rec.created_at else "",
                rec.algorithm,
                rec.source_name,
                str(rec.stream_size),
                str(rec.reservoir_size),
                f"{rec.sampling_time_ms:.2f}",
                f"{rec.accuracy:.4f}",
                f"{rec.f1_score:.4f}",
            ]
            for col_idx, val in enumerate(values):
                self.table_history.setItem(row_idx, col_idx, QTableWidgetItem(val))

        self.lbl_total_runs.setText(f"Всего запусков: {len(records)}")
        self.canvas.update_charts(records, latest_result=latest_result)

    def _on_export_subsample(self) -> None:
        if not self.last_subsample:
            QMessageBox.information(
                self, "Экспорт", "Сначала выполните выборку, чтобы экспортировать подвыборку."
            )
            return

        out_path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить подвыборку", "exported_subsample.csv", "CSV Files (*.csv)"
        )
        if not out_path:
            return

        n_features = len(self.last_subsample[0].features)
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([f"f{i + 1}" for i in range(n_features)] + ["label"])
            for item in self.last_subsample:
                writer.writerow([*item.features, item.label])

        self._log(f"Подвыборка ({len(self.last_subsample)} строк) сохранена в {out_path}")

    def _on_clear_history(self) -> None:
        answer = QMessageBox.question(
            self,
            "Подтверждение",
            "Удалить всю историю экспериментов из базы данных?",
        )
        if answer == QMessageBox.StandardButton.Yes:
            try:
                deleted = self.db.clear_experiments()
                self._load_history()
                self._log(f"История очищена (удалено записей: {deleted}).")
            except ReservoirAppError as exc:
                self._log(f"Ошибка очистки БД: {exc}")
                QMessageBox.warning(self, "Ошибка БД", str(exc))

    def _on_help(self) -> None:
        dialog = HelpDialog(self)
        dialog.exec()

    def _on_about(self) -> None:
        QMessageBox.information(
            self,
            "О программе",
            "Курсовая работа: «Реализация алгоритма резервуарной выборки для формирования обучающей подвыборки».\n\n"
            "Алгоритмы: Algorithm R, Algorithm L, Stratified Reservoir Sampling.\n"
            "Стек: Python 3.12, PySide6, FastAPI, scikit-learn, SQLAlchemy, PostgreSQL, Docker.\n\n"
            "Для открытия подробной инструкции нажмите F1 или выберите «Справка → Руководство пользователя».",
        )


def main() -> None:
    app = QApplication(sys.argv)
    window = ReservoirMainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()