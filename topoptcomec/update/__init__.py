# topoptcomec/update/__init__.py
# MIT License - Copyright (c) 2025-2027 Luc Prevost
# Installation-independent update service shared by the CLI and the GUI.

from __future__ import annotations

from .errors import (
    InstallationError,
    NetworkError,
    RateLimitError,
    ReleaseMetadataError,
    UpdateError,
    VersionError,
)
from .github import (
    LATEST_RELEASE_URL,
    REPOSITORY,
    GithubReleaseClient,
    parse_version_tag,
)
from .installer import (
    build_plan,
    detect_installation,
    install_update,
)
from .models import (
    Installation,
    InstallationKind,
    ReleaseInfo,
    UpdateCheck,
    UpdatePlan,
    UpdateResult,
    UpdateStatus,
)
from .service import check_for_update, determine_status

__all__ = [
    "LATEST_RELEASE_URL",
    "REPOSITORY",
    "GithubReleaseClient",
    "Installation",
    "InstallationError",
    "InstallationKind",
    "NetworkError",
    "RateLimitError",
    "ReleaseInfo",
    "ReleaseMetadataError",
    "UpdateCheck",
    "UpdateError",
    "UpdatePlan",
    "UpdateResult",
    "UpdateStatus",
    "VersionError",
    "build_plan",
    "check_for_update",
    "detect_installation",
    "determine_status",
    "install_update",
    "parse_version_tag",
]
