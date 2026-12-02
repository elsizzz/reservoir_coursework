"""Пользовательские исключения приложения резервуарной выборки."""


class ReservoirAppError(Exception):
    """Базовое исключение для всех ошибок приложения."""


class InvalidParameterError(ReservoirAppError):
    """Выбрасывается при некорректных параметрах выборки (например, k <= 0)."""


class EmptyStreamError(ReservoirAppError):
    """Выбрасывается при попытке сформировать выборку из пустого потока данных."""


class DataFormatError(ReservoirAppError):
    """Выбрасывается при ошибке чтения CSV или некорректном формате признаков/меток."""


class ModelTrainingError(ReservoirAppError):
    """Выбрасывается при невозможности обучить модель на полученной подвыборке."""


class DatabaseOperationError(ReservoirAppError):
    """Выбрасывается при сбое подключения или записи в базу данных."""