from datetime import datetime, timezone
from typing import TYPE_CHECKING

from boto3.session import Session
from botocore.credentials import Credentials

if TYPE_CHECKING:
    from obstore.store import S3Credential


class Boto3CredentialProvider:
    """Share boto3's credential chain with object store readers.

    For example, ``S3Store("bucket", credential_provider=Boto3CredentialProvider())``
    can reuse a boto3 profile with an assumed role.
    """

    credentials: Credentials

    def __init__(self, session: Session | None = None) -> None:
        """Bind the credentials from a boto3 session.

        Args:
            session: A configured session, or ``None`` for the default chain.
        """
        session = session or Session()
        credentials = session.get_credentials()
        if credentials is None:
            raise ValueError("Received None from session.get_credentials")

        self.credentials = credentials

    def __call__(self) -> "S3Credential":
        """Return a current credential snapshot and its expiry, if known."""
        frozen_credentials = self.credentials.get_frozen_credentials()
        if not frozen_credentials.access_key or not frozen_credentials.secret_key:
            raise ValueError(
                "Access key or secret key is None from session.get_credentials"
            )

        # Botocore exposes the deadline on the live refreshable credentials
        # rather than on the frozen snapshot. Pass it on so obstore and Polars
        # know when to invoke this callback again; static keys have no expiry.
        expiry = getattr(self.credentials, "_expiry_time", None)
        return {
            "access_key_id": frozen_credentials.access_key,
            "secret_access_key": frozen_credentials.secret_key,
            "token": frozen_credentials.token,
            "expires_at": expiry.astimezone(timezone.utc)
            if isinstance(expiry, datetime)
            else None,
        }
