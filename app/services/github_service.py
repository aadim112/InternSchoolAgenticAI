"""Asynchronous GitHub service for retrieving commit code changes."""

from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import jwt

from app.core.config import Settings
from app.core.exceptions import (
    GitHubAPIError,
    GitHubConfigurationError,
    GitHubConnectionError,
    GitHubResourceNotFoundError,
    GitHubTimeoutError,
)
from app.utils.logging import get_logger

logger = get_logger(__name__)

_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
_COMMIT_HASH_PATTERN = re.compile(r"^[0-9a-fA-F]{6,40}$")
_NOISY_FILES = frozenset(
    {
        "package-lock.json",
        "yarn.lock",
        "pnpm-lock.yaml",
        "poetry.lock",
        "Cargo.lock",
        "composer.lock",
    }
)


@dataclass(frozen=True)
class CommitFileChange:
    """Single file modification inside a GitHub commit."""

    filename: str
    status: str
    additions: int
    deletions: int
    patch: str | None = None


@dataclass(frozen=True)
class CommitChangeSet:
    """Normalized commit metadata and code changes fetched from GitHub."""

    sha: str
    message: str
    author: str
    files: list[CommitFileChange] = field(default_factory=list)
    repository: str | None = None


class GitHubService:
    """Retrieves commit details and code diffs from the GitHub REST API."""

    def __init__(
        self,
        settings: Settings,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._base_url = settings.github_api_base_url.rstrip("/")
        self._owns_client = http_client is None
        self._installation_access_token: str | None = None
        self._installation_token_expires_at = 0.0
        self._installation_token_lock = asyncio.Lock()

        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "Local-AI-Engine/1.0",
        }

        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=httpx.Timeout(settings.github_timeout_seconds, connect=5.0),
        )

    async def aclose(self) -> None:
        """Close owned HTTP client."""
        if self._owns_client:
            await self._client.aclose()

    def resolve_repository(self, repo_input: str | None) -> tuple[str, str]:
        """Resolve (owner, repo) from request input or configured org/default settings."""
        raw = (repo_input or self._settings.github_default_repo or "").strip()
        if not raw:
            raise GitHubConfigurationError(
                "GitHub repository is required. Provide 'repo' (e.g. 'my-org/my-repo' or repo name) "
                "or configure GITHUB_DEFAULT_REPO in environment."
            )

        if raw.startswith(("http://", "https://")):
            parsed = urlparse(raw)
            if parsed.netloc.lower() not in {"github.com", "www.github.com"}:
                raise GitHubConfigurationError(f"Unsupported GitHub repository URL host: '{parsed.netloc}'.")
            parts = [p for p in parsed.path.strip("/").split("/") if p]
            if len(parts) < 2:
                raise GitHubConfigurationError(f"Invalid GitHub repository URL: '{raw}'.")
            owner, repo = parts[0], parts[1]
        elif raw.startswith("git@github.com:"):
            path_part = raw.split(":", 1)[1].strip("/")
            parts = path_part.split("/")
            if len(parts) != 2:
                raise GitHubConfigurationError(f"Invalid GitHub SSH repository format: '{raw}'.")
            owner, repo = parts[0], parts[1]
        elif "/" in raw:
            parts = [p for p in raw.strip("/").split("/") if p]
            if len(parts) != 2:
                raise GitHubConfigurationError(
                    f"Invalid repository '{raw}'. Expected 'owner/repo' format."
                )
            owner, repo = parts[0], parts[1]
        else:
            if not self._settings.github_org:
                raise GitHubConfigurationError(
                    f"Repository '{raw}' is missing organization/owner and GITHUB_ORG is not configured."
                )
            owner = self._settings.github_org.strip()
            repo = raw

        if repo.endswith(".git"):
            repo = repo[:-4]

        if not _SEGMENT_PATTERN.match(owner) or not _SEGMENT_PATTERN.match(repo):
            raise GitHubConfigurationError(f"Invalid GitHub owner or repository name: '{owner}/{repo}'.")

        return owner, repo

    @staticmethod
    def validate_commit_hash(commit_hash: str) -> str:
        """Validate and normalize a git commit SHA."""
        cleaned = commit_hash.strip()
        if not _COMMIT_HASH_PATTERN.match(cleaned):
            raise GitHubConfigurationError(
                f"Invalid commit hash '{commit_hash}'. Expected 6 to 40 hexadecimal characters."
            )
        return cleaned

    async def fetch_commits(
        self,
        *,
        commits: list[str],
        repo: str | None = None,
    ) -> tuple[str, list[CommitChangeSet]]:
        """Fetch commit diffs from a specified repository or discover them within the configured org."""
        validated_hashes = [self.validate_commit_hash(c) for c in commits]
        if repo:
            owner, repo_name = self.resolve_repository(repo)
            resolved_repositories = [f"{owner}/{repo_name}"] * len(validated_hashes)
            context_name = f"{owner}/{repo_name}"
        elif self._settings.github_org:
            organization = (self._settings.github_org or "").strip()
            resolved_repositories = await asyncio.gather(
                *(self._find_commit_repository(sha, organization) for sha in validated_hashes)
            )
            context_name = f"repositories in {organization}"
        elif self._settings.github_default_repo:
            owner, repo_name = self.resolve_repository(None)
            resolved_repositories = [f"{owner}/{repo_name}"] * len(validated_hashes)
            context_name = f"{owner}/{repo_name}"
        else:
            raise GitHubConfigurationError(
                "GITHUB_ORG is required to locate commits when 'repo' is omitted, "
                "or configure GITHUB_DEFAULT_REPO for a fixed repository."
            )

        semaphore = asyncio.Semaphore(4)

        async def _fetch_one(sha: str, repository: str) -> CommitChangeSet:
            async with semaphore:
                owner, repo_name = repository.split("/", 1)
                return await self._fetch_single_commit(owner, repo_name, sha)

        changesets = await asyncio.gather(
            *(
                _fetch_one(sha, repository)
                for sha, repository in zip(validated_hashes, resolved_repositories)
            )
        )
        return context_name, list(changesets)

    async def _get_authorization_headers(self) -> dict[str, str]:
        """Return a static token or a cached GitHub App installation token."""
        app_settings = (
            self._settings.github_app_id,
            self._settings.github_installation_id,
            self._settings.github_private_key_path,
        )
        if any(app_settings) and not all(app_settings):
            raise GitHubConfigurationError(
                "GitHub App authentication requires GITHUB_APP_ID, "
                "GITHUB_INSTALLATION_ID, and GITHUB_PRIVATE_KEY_PATH."
            )

        if all(app_settings):
            async with self._installation_token_lock:
                now = time.monotonic()
                if (
                    self._installation_access_token
                    and now < self._installation_token_expires_at - 60
                ):
                    return {"Authorization": f"Bearer {self._installation_access_token}"}
                token = await self._create_installation_access_token()
                self._installation_access_token = token
                return {"Authorization": f"Bearer {token}"}

        if self._settings.github_token:
            return {"Authorization": f"Bearer {self._settings.github_token}"}
        return {}

    async def _create_installation_access_token(self) -> str:
        """Authenticate as the GitHub App and exchange its JWT for an installation token."""
        key_path = Path(self._settings.github_private_key_path or "")
        try:
            private_key = key_path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise GitHubConfigurationError(
                f"Cannot read GitHub App private key at {key_path}."
            ) from exc

        now = int(time.time())
        app_id = self._settings.github_app_id
        if app_id is None:
            raise GitHubConfigurationError("GITHUB_APP_ID is required for GitHub App authentication.")
        try:
            app_jwt = jwt.encode(
                {"iat": now - 60, "exp": now + 540, "iss": str(app_id)},
                private_key,
                algorithm="RS256",
            )
        except (jwt.PyJWTError, TypeError, ValueError) as exc:
            raise GitHubConfigurationError(
                "Could not sign a GitHub App JWT. Verify the private key is a valid RSA PEM."
            ) from exc

        installation_id = self._settings.github_installation_id
        try:
            response = await self._client.post(
                f"/app/installations/{installation_id}/access_tokens",
                headers={"Authorization": f"Bearer {app_jwt}"},
            )
            response.raise_for_status()
            payload = response.json()
        except httpx.TimeoutException as exc:
            raise GitHubTimeoutError("Timed out creating a GitHub App installation token.") from exc
        except httpx.ConnectError as exc:
            raise GitHubConnectionError(
                f"Unable to connect to GitHub API at {self._base_url}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            detail = self._extract_error_detail(exc.response)
            raise GitHubAPIError(
                f"GitHub App authentication failed with HTTP {exc.response.status_code}: {detail}",
                status_code=502,
                error_code="github_app_auth_failed",
            ) from exc
        except httpx.HTTPError as exc:
            raise GitHubConnectionError(f"HTTP error creating GitHub App token: {exc}") from exc
        except ValueError as exc:
            raise GitHubAPIError("GitHub returned invalid JSON while creating an App token.") from exc

        if not isinstance(payload, dict):
            raise GitHubAPIError("GitHub App token response was not a JSON object.")
        token = payload.get("token")
        if not isinstance(token, str) or not token:
            raise GitHubAPIError("GitHub App token response did not contain a token.")
        expires_at = payload.get("expires_at")
        if not isinstance(expires_at, str):
            raise GitHubAPIError("GitHub App token response did not contain an expires_at value.")
        try:
            expiry = datetime.fromisoformat(expires_at.replace("Z", "+00:00"))
            if expiry.tzinfo is None:
                expiry = expiry.replace(tzinfo=timezone.utc)
            remaining = (expiry - datetime.now(timezone.utc)).total_seconds()
            if remaining <= 60:
                raise GitHubAPIError("GitHub App returned an installation token that is about to expire.")
            self._installation_token_expires_at = time.monotonic() + remaining
        except ValueError as exc:
            raise GitHubAPIError("GitHub App token response contained an invalid expires_at value.") from exc
        return token

    async def _find_commit_repository(self, sha: str, organization: str) -> str:
        """Find which repository in the configured organization contains the commit."""
        auth_headers = await self._get_authorization_headers()
        try:
            response = await self._client.get(
                "/search/commits",
                params={"q": f"hash:{sha} org:{organization}", "per_page": 100},
                headers=auth_headers,
            )
        except httpx.TimeoutException as exc:
            raise GitHubTimeoutError(f"Timed out searching GitHub for commit '{sha}'.") from exc
        except httpx.ConnectError as exc:
            raise GitHubConnectionError(
                f"Unable to connect to GitHub API at {self._base_url}."
            ) from exc
        except httpx.HTTPError as exc:
            raise GitHubConnectionError(f"HTTP error searching GitHub commits: {exc}") from exc

        if response.status_code == 401:
            raise GitHubAPIError(
                "GitHub denied commit search authentication. Verify the GitHub App credentials.",
                status_code=502,
                error_code="github_access_denied",
            )
        if response.status_code == 200:
            try:
                payload = response.json()
            except ValueError as exc:
                raise GitHubAPIError("GitHub returned invalid JSON while searching commits.") from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
                raise GitHubAPIError("Unexpected response structure from GitHub commit search.")

            matches = self._matching_search_results(
                payload["items"],
                sha=sha,
                organization=organization,
            )
            if len(matches) > 1:
                raise GitHubConfigurationError(
                    f"Commit prefix '{sha}' matches multiple commits in '{organization}'. "
                    "Provide the full commit SHA."
                )
            if matches:
                return next(iter(matches.values()))
        elif response.status_code not in {403, 404, 422}:
            detail = self._extract_error_detail(response)
            raise GitHubAPIError(
                f"GitHub commit search returned HTTP {response.status_code}: {detail}"
            )

        # GitHub commit search only indexes default branches; scan accessible repos
        # so commits that exist only on feature branches can still be resolved.
        return await self._scan_organization_repositories(
            sha=sha,
            organization=organization,
            headers=auth_headers,
        )

    @staticmethod
    def _matching_search_results(
        items: list[Any],
        *,
        sha: str,
        organization: str,
    ) -> dict[str, str]:
        matches: dict[str, str] = {}
        for item in items:
            if not isinstance(item, dict):
                continue
            result_sha = str(item.get("sha") or "").lower()
            repository = item.get("repository")
            if not isinstance(repository, dict):
                continue
            full_name = str(repository.get("full_name") or "")
            owner = full_name.split("/", 1)[0] if "/" in full_name else ""
            if result_sha.startswith(sha.lower()) and owner.casefold() == organization.casefold():
                matches[result_sha] = full_name
        return matches

    async def _scan_organization_repositories(
        self,
        *,
        sha: str,
        organization: str,
        headers: dict[str, str],
    ) -> str:
        """Check accessible organization repositories for commits outside default branches."""
        repositories: list[str] = []
        page = 1
        while True:
            try:
                response = await self._client.get(
                    f"/orgs/{organization}/repos",
                    params={"type": "all", "per_page": 100, "page": page},
                    headers=headers,
                )
                response.raise_for_status()
                page_repositories = response.json()
            except httpx.TimeoutException as exc:
                raise GitHubTimeoutError(
                    f"Timed out listing repositories in GitHub organization '{organization}'."
                ) from exc
            except httpx.ConnectError as exc:
                raise GitHubConnectionError(
                    f"Unable to connect to GitHub API at {self._base_url}."
                ) from exc
            except httpx.HTTPStatusError as exc:
                status_code = exc.response.status_code
                detail = self._extract_error_detail(exc.response)
                if status_code in {401, 403}:
                    raise GitHubAPIError(
                        f"GitHub denied repository listing for '{organization}': {detail}",
                        status_code=502,
                        error_code="github_access_denied",
                    ) from exc
                raise GitHubAPIError(
                    f"GitHub repository listing returned HTTP {status_code}: {detail}"
                ) from exc
            except httpx.HTTPError as exc:
                raise GitHubConnectionError(f"HTTP error listing organization repositories: {exc}") from exc
            except ValueError as exc:
                raise GitHubAPIError("GitHub returned invalid JSON while listing repositories.") from exc

            if not isinstance(page_repositories, list):
                raise GitHubAPIError("Unexpected response structure from GitHub repository listing.")
            for repository in page_repositories:
                if not isinstance(repository, dict):
                    continue
                full_name = str(repository.get("full_name") or "")
                owner = full_name.split("/", 1)[0] if "/" in full_name else ""
                if owner.casefold() == organization.casefold():
                    repositories.append(full_name)
            if len(page_repositories) < 100:
                break
            page += 1
            if page > 1000:
                raise GitHubAPIError(
                    f"Repository listing for '{organization}' exceeded the supported page limit."
                )

        matches: dict[str, str] = {}
        for index in range(0, len(repositories), 4):
            batch = repositories[index : index + 4]
            results = await asyncio.gather(
                *(self._check_commit_in_repository(repository, sha, headers) for repository in batch)
            )
            for repository, result_sha in zip(batch, results):
                if result_sha:
                    matches[result_sha.lower()] = repository
            if len(matches) > 1:
                raise GitHubConfigurationError(
                    f"Commit prefix '{sha}' matches multiple commits in '{organization}'. "
                    "Provide the full commit SHA."
                )
            if matches:
                return next(iter(matches.values()))

        raise GitHubResourceNotFoundError(
            f"Commit '{sha}' was not found in GitHub organization '{organization}'. "
            "Check the SHA, organization, and GitHub App repository access."
        )

    async def _check_commit_in_repository(
        self,
        repository: str,
        sha: str,
        headers: dict[str, str],
    ) -> str | None:
        """Return the matching SHA if this repository contains it."""
        try:
            response = await self._client.get(
                f"/repos/{repository}/commits/{sha}",
                headers=headers,
            )
        except httpx.TimeoutException as exc:
            raise GitHubTimeoutError(
                f"Timed out checking commit '{sha}' in '{repository}'."
            ) from exc
        except httpx.ConnectError as exc:
            raise GitHubConnectionError(
                f"Unable to connect to GitHub API at {self._base_url}."
            ) from exc
        except httpx.HTTPError as exc:
            raise GitHubConnectionError(f"HTTP error checking commit repository: {exc}") from exc

        if response.status_code in {404, 422}:
            return None
        if response.is_error:
            detail = self._extract_error_detail(response)
            if response.status_code in {401, 403}:
                raise GitHubAPIError(
                    f"GitHub denied access to '{repository}': {detail}",
                    status_code=502,
                    error_code="github_access_denied",
                )
            raise GitHubAPIError(
                f"GitHub returned HTTP {response.status_code} checking '{repository}@{sha}': {detail}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise GitHubAPIError(
                f"GitHub returned invalid JSON checking '{repository}@{sha}'."
            ) from exc
        if not isinstance(payload, dict):
            raise GitHubAPIError(
                f"Unexpected response while checking '{repository}@{sha}'."
            )
        result_sha = str(payload.get("sha") or "")
        if result_sha.lower().startswith(sha.lower()):
            return result_sha
        return None

    async def _fetch_single_commit(self, owner: str, repo: str, sha: str) -> CommitChangeSet:
        url_path = f"/repos/{owner}/{repo}/commits/{sha}"
        try:
            response = await self._client.get(
                url_path,
                headers=await self._get_authorization_headers(),
            )
            response.raise_for_status()
            data = response.json()
        except httpx.TimeoutException as exc:
            raise GitHubTimeoutError(
                f"Timed out fetching commit '{sha}' from GitHub repository '{owner}/{repo}'."
            ) from exc
        except httpx.ConnectError as exc:
            raise GitHubConnectionError(
                f"Unable to connect to GitHub API at {self._base_url}."
            ) from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            detail = self._extract_error_detail(exc.response)
            if status_code == 404 or status_code == 422:
                raise GitHubResourceNotFoundError(
                    f"Commit '{sha}' or repository '{owner}/{repo}' was not found on GitHub: {detail}"
                ) from exc
            if status_code in {401, 403}:
                raise GitHubAPIError(
                    f"GitHub access denied or rate-limited for '{owner}/{repo}': {detail}",
                    status_code=502,
                    error_code="github_access_denied",
                ) from exc
            raise GitHubAPIError(
                f"GitHub API returned HTTP {status_code} for '{owner}/{repo}@{sha}': {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise GitHubConnectionError(f"HTTP error communicating with GitHub API: {exc}") from exc
        except ValueError as exc:
            raise GitHubAPIError("GitHub API returned invalid JSON.") from exc

        commit_info = data.get("commit") or {}
        author_info = commit_info.get("author") or {}
        raw_files = data.get("files") or []

        files: list[CommitFileChange] = []
        for f in raw_files:
            if not isinstance(f, dict) or not f.get("filename"):
                continue
            filename = str(f["filename"])
            base_name = filename.rsplit("/", 1)[-1]
            patch = f.get("patch")
            if base_name in _NOISY_FILES:
                patch = "[lockfile diff omitted]"
            files.append(
                CommitFileChange(
                    filename=filename,
                    status=str(f.get("status", "modified")),
                    additions=int(f.get("additions") or 0),
                    deletions=int(f.get("deletions") or 0),
                    patch=str(patch) if patch is not None else None,
                )
            )

        logger.info(
            "Retrieved GitHub commit diff",
            extra={
                "extra_data": {
                    "repository": f"{owner}/{repo}",
                    "sha": str(data.get("sha", sha))[:12],
                    "files_changed": len(files),
                }
            },
        )
        return CommitChangeSet(
            sha=str(data.get("sha") or sha),
            message=str(commit_info.get("message") or "").strip(),
            author=str(author_info.get("name") or "unknown"),
            files=files,
            repository=f"{owner}/{repo}",
        )

    def format_changes_for_prompt(self, repo_full_name: str, changesets: list[CommitChangeSet]) -> str:
        """Render fetched commit diffs into a compact, budget-bounded prompt context."""
        max_chars = self._settings.github_max_diff_chars
        sections: list[str] = [f"Repository: {repo_full_name}"]
        current_len = len(sections[0])
        truncated = False

        for cs in changesets:
            repository = cs.repository or repo_full_name
            header = (
                f"\n--- Commit {cs.sha[:12]} from {repository} by {cs.author} ---\n"
                f"Message: {cs.message or '(no message)'}\n"
                f"Changed files ({len(cs.files)}):"
            )
            if current_len + len(header) > max_chars:
                truncated = True
                break
            sections.append(header)
            current_len += len(header)

            for file_change in cs.files:
                file_header = (
                    f"\nFile: {file_change.filename} [{file_change.status}] "
                    f"(+{file_change.additions}/-{file_change.deletions})"
                )
                patch_text = f"\n{file_change.patch}" if file_change.patch else "\n[no textual diff]"
                block = file_header + patch_text

                if current_len + len(block) > max_chars:
                    remaining = max_chars - current_len
                    if remaining > len(file_header) + 60:
                        sections.append(block[: remaining - 24] + "\n...[diff truncated]")
                    truncated = True
                    break
                sections.append(block)
                current_len += len(block)

            if truncated:
                break

        if truncated:
            sections.append("\n[Note: Remaining diff output was truncated to fit model context budget.]")

        return "\n".join(sections)

    @staticmethod
    def _extract_error_detail(response: httpx.Response) -> str:
        try:
            body: Any = response.json()
            if isinstance(body, dict) and "message" in body:
                return str(body["message"])
        except Exception:
            pass
        return response.text[:200] or "Unknown GitHub error"
