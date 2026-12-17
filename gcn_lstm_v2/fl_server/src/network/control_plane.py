"""HTTP access to the NestJS control plane."""

from hmac import compare_digest

import requests

from ..core.exceptions import AgentAccessDeniedError, AuthError, ControlPlaneUnavailableError
from ..domain.models import LocalConfig

REQUEST_TIMEOUT = (3.0, 5.0)


class ControlPlaneClient:
    def __init__(self, config: LocalConfig) -> None:
        self._server_url = f"{config.control_plane_url}/internal/fl/servers/{config.server_id}"
        self._credentials = config.service_credentials

    def url(self, resource: str) -> str:
        return f"{self._server_url}/{resource}"

    def session(self) -> requests.Session:
        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {self._credentials}"
        session.headers["Accept"] = "application/json"
        return session

    def verify_agent(self, agent_id: str, api_key: str, instance_id: str) -> None:
        """Check the agent key and its current grant with NestJS."""
        try:
            with self.session() as session:
                response = session.post(
                    self.url("agents/verify"),
                    json={"apiKey": api_key},
                    headers={"x-instance-id": instance_id},
                    timeout=REQUEST_TIMEOUT,
                    allow_redirects=False,
                )
            if response.status_code in (400, 401):
                raise AuthError("Invalid agent credentials")
            if response.status_code == 409:
                raise AgentAccessDeniedError("AGENT_LEASE_CONFLICT: Instance does not own the Agent lease")
            if response.status_code == 403:
                try:
                    denial = response.json()
                except ValueError:
                    denial = None
                if isinstance(denial, dict):
                    code, message = denial.get("code"), denial.get("message")
                    if isinstance(code, str) and isinstance(message, str):
                        raise AgentAccessDeniedError(f"{code}: {message}")
                raise AgentAccessDeniedError("Agent does not have FL access")
            if response.status_code != 200:
                raise ControlPlaneUnavailableError(
                    f"Agent verification returned HTTP {response.status_code}"
                )
            result = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise ControlPlaneUnavailableError("Could not verify agent with the control plane") from exc

        if not isinstance(result, dict) or result.get("status") != "VALID":
            raise ControlPlaneUnavailableError("Unexpected agent verification response")
        verified_id = result.get("agentId")
        if not isinstance(verified_id, str) or not compare_digest(
            verified_id.encode("utf-8"), agent_id.encode("utf-8")
        ):
            raise AuthError("Invalid agent credentials")
