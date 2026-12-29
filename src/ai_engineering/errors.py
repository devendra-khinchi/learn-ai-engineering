class AppError(Exception):
    """An expected problem. The message is safe to show to the user."""


class PromptTooLongError(AppError):
    pass


class DailyLimitError(AppError):
    pass
