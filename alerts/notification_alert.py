"""SMTP email notifications on background thread with cooldown."""

from __future__ import annotations

import logging
import smtplib
import threading
import time
from email.mime.text import MIMEText
from types import TracebackType
from typing import Final, Optional, Type

from config import (
    EMAIL_COOLDOWN_SEC,
    EMAIL_SOCKET_TIMEOUT_SEC,
    EMAIL_SUBJECT_ALERT,
    EMAIL_SUBJECT_WARNING,
    EmailConfig,
    STATE_ALERT,
    STATE_WARNING,
    get_email_config,
)

logger: Final[logging.Logger] = logging.getLogger(__name__)


class NotificationAlert:
    """Send email alerts asynchronously with rate limiting."""

    def __init__(self, email_config: Optional[EmailConfig] = None) -> None:
        """Initialize notification handler.

        Args:
            email_config: SMTP settings; loads from environment if None.
        """
        self._config = email_config or get_email_config()
        self._lock = threading.Lock()
        self._last_sent_time: float = 0.0
        self._shutdown = threading.Event()

    def __enter__(self) -> "NotificationAlert":
        """Enter context manager.

        Returns:
            Self reference.
        """
        return self

    def __exit__(
        self,
        exc_type: Optional[Type[BaseException]],
        exc_val: Optional[BaseException],
        exc_tb: Optional[TracebackType],
    ) -> None:
        """Signal shutdown to pending workers."""
        self.close()

    def close(self) -> None:
        """Stop accepting new notification tasks."""
        self._shutdown.set()

    @property
    def is_enabled(self) -> bool:
        """Return True if email notifications are configured and enabled."""
        return self._config.enabled and self._has_required_fields()

    def notify_for_state(
        self,
        state: str,
        ear: float,
        mar: float,
        driver_name: str = "default",
    ) -> None:
        """Queue email for WARNING or ALERT states.

        Args:
            state: Current drowsiness state.
            ear: Current EAR value.
            mar: Current MAR value.
            driver_name: Driver profile name for message body.
        """
        if state == STATE_ALERT:
            subject = EMAIL_SUBJECT_ALERT
        elif state == STATE_WARNING:
            subject = EMAIL_SUBJECT_WARNING
        else:
            return

        body = (
            f"Driver: {driver_name}\n"
            f"State: {state}\n"
            f"EAR: {ear:.4f}\n"
            f"MAR: {mar:.4f}\n"
            f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
        )
        self.send_async(subject, body)

    def send_async(self, subject: str, body: str) -> None:
        """Send email on a daemon thread if cooldown allows.

        Args:
            subject: Email subject line.
            body: Plain-text body.
        """
        if not self.is_enabled:
            return
        if self._shutdown.is_set():
            return

        now = time.monotonic()
        with self._lock:
            if now - self._last_sent_time < EMAIL_COOLDOWN_SEC:
                logger.debug("Email cooldown active")
                return
            self._last_sent_time = now

        thread = threading.Thread(
            target=self._send_email,
            args=(subject, body),
            name="email-alert",
            daemon=True,
        )
        thread.start()

    def _send_email(self, subject: str, body: str) -> None:
        """Send email synchronously (runs on worker thread).

        Args:
            subject: Email subject.
            body: Email body.
        """
        full_subject = f"{self._config.subject_prefix} {subject}"
        message = MIMEText(body)
        message["Subject"] = full_subject
        message["From"] = self._config.sender
        message["To"] = self._config.recipient

        try:
            if self._config.use_tls:
                with smtplib.SMTP(
                    self._config.smtp_host,
                    self._config.smtp_port,
                    timeout=EMAIL_SOCKET_TIMEOUT_SEC,
                ) as server:
                    server.starttls()
                    if self._config.username:
                        server.login(self._config.username, self._config.password)
                    server.sendmail(
                        self._config.sender,
                        [self._config.recipient],
                        message.as_string(),
                    )
            else:
                with smtplib.SMTP(
                    self._config.smtp_host,
                    self._config.smtp_port,
                    timeout=EMAIL_SOCKET_TIMEOUT_SEC,
                ) as server:
                    if self._config.username:
                        server.login(self._config.username, self._config.password)
                    server.sendmail(
                        self._config.sender,
                        [self._config.recipient],
                        message.as_string(),
                    )
            logger.info("Email sent: %s", full_subject)
        except smtplib.SMTPException as exc:
            logger.error("SMTP error: %s", exc)
        except OSError as exc:
            logger.error("Network error sending email: %s", exc)

    def _has_required_fields(self) -> bool:
        """Check that required SMTP fields are non-empty.

        Returns:
            True if configuration is complete.
        """
        required = (
            self._config.smtp_host,
            self._config.sender,
            self._config.recipient,
        )
        return all(field.strip() for field in required)
