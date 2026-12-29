"""Transport guard shared by both hardware-capable web consoles."""

from ipaddress import ip_address
from urllib.parse import urlsplit


def _loopback(host):
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def control_peer_allowed(peer, authority, origin=None, scheme="http"):
    """Use the actual socket peer, and reject cross-site browser writes."""
    if not _loopback(peer):
        return False
    try:
        host = urlsplit(f"{scheme}://{authority}")
        if (host.username is not None or host.path or host.query or host.fragment
                or (host.hostname != "localhost" and not _loopback(host.hostname))):
            return False
        if origin is None:  # native clients like the local LeRobot adapter
            return True
        source = urlsplit(origin)
        return (source.scheme == scheme and source.hostname == host.hostname
                and source.username is None and not (source.path or source.query or source.fragment)
                and (source.port or (443 if scheme == "https" else 80))
                == (host.port or (443 if scheme == "https" else 80)))
    except (ValueError, TypeError):
        return False


class LocalControlGuard:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind == "websocket" or (kind == "http" and scope["method"] not in {"GET", "HEAD", "OPTIONS"}):
            headers = dict(scope.get("headers", ()))
            peer = (scope.get("client") or ("",))[0]
            host = headers.get(b"host", b"").decode("latin1")
            raw = headers.get(b"origin")
            origin = raw.decode("latin1") if raw is not None else None
            scheme = {"ws": "http", "wss": "https"}.get(scope.get("scheme"), scope.get("scheme", "http"))
            if not control_peer_allowed(peer, host, origin, scheme):
                if kind == "websocket":
                    await send({"type": "websocket.close", "code": 1008, "reason": "LOCAL_CONTROL_ONLY"})
                else:
                    await send({"type": "http.response.start", "status": 403,
                                "headers": [(b"content-type", b"application/json")]})
                    await send({"type": "http.response.body", "body": b'{"error":"LOCAL_CONTROL_ONLY"}'})
                return
        await self.app(scope, receive, send)
