from fastapi import status


class AppException(Exception):
    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


class DocumentNotFoundError(AppException):
    status_code = status.HTTP_404_NOT_FOUND


class DocumentAlreadyProcessingError(AppException):
    status_code = status.HTTP_409_CONFLICT


class LLMUnavailableError(AppException):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE


class ValidationError(AppException):
    status_code = status.HTTP_400_BAD_REQUEST


class ConversationAlreadyProcessingError(AppException):
    status_code = status.HTTP_409_CONFLICT


class ConversationNotFoundError(AppException):
    status_code = status.HTTP_404_NOT_FOUND
