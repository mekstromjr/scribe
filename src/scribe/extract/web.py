"""Article extraction for links.

trafilatura is used rather than a hand-rolled readability pass: it strips nav, ads, and
boilerplate, and returns the article body as markdown, which is already the shape the vault
note wants.
"""

from __future__ import annotations

import ipaddress
import socket

import httpcore
import httpx
import trafilatura

from scribe.config import Settings
from scribe.document import Document, Method, Page


class ExtractionError(RuntimeError):
    pass


class BlockedAddressError(ExtractionError):
    """A link points somewhere scribe must not fetch: a non-web scheme, or a host that
    resolves to a private, loopback, link-local or otherwise non-public address."""


ALLOWED_SCHEMES = frozenset({"http", "https"})
MAX_REDIRECTS = 5


def _resolve(host: str, port: int) -> list[str]:
    """Every address `host` resolves to. A seam for tests, which must not touch DNS."""
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def _is_public(address: str) -> bool:
    ip = ipaddress.ip_address(address.split("%", 1)[0])  # drop an IPv6 zone id
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    # is_global excludes private, loopback, link-local, CGNAT (100.64/10), unspecified and
    # reserved ranges, but counts most multicast as global, so refuse multicast separately.
    return ip.is_global and not ip.is_multicast


def _checked_addresses(host: str, port: int) -> list[str]:
    """Resolve `host` and return its addresses, refusing if *any* of them is non-public.

    All of them, not just the first: a name with one public and one private record would
    otherwise let the connection land on the private one.
    """
    try:
        addresses = _resolve(host, port)
    except (socket.gaierror, UnicodeError) as exc:
        raise ExtractionError(f"could not resolve {host}: {exc}") from exc
    if not addresses:
        raise ExtractionError(f"could not resolve {host}")
    for address in addresses:
        try:
            public = _is_public(address)
        except ValueError:
            public = False
        if not public:
            raise BlockedAddressError(
                f"refusing to fetch {host}: it resolves to a non-public address"
            )
    return addresses


def _check_url(url: httpx.URL) -> None:
    """Scheme and address check for one hop, run before every request."""
    if url.scheme not in ALLOWED_SCHEMES:
        raise BlockedAddressError(f"refusing to fetch a {url.scheme or 'schemeless'} URL")
    if not url.host:
        raise ExtractionError(f"no host in {url}")
    _checked_addresses(url.host, url.port or (443 if url.scheme == "https" else 80))


class _PublicOnlyBackend(httpcore.SyncBackend):
    """Network backend that resolves and checks the host itself, then connects to the
    address it checked.

    This is what defeats DNS rebinding: a name that resolves public during the pre-flight
    check and private a moment later is checked again here, at the only lookup that decides
    where the socket goes. TLS is unaffected, because httpcore takes SNI and certificate
    verification from the URL's host, not from the address passed to connect_tcp.
    """

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        address = _checked_addresses(host, port)[0]
        return super().connect_tcp(
            address, port, timeout=timeout, local_address=local_address,
            socket_options=socket_options,
        )


def _build_client(settings: Settings) -> httpx.Client:
    transport = httpx.HTTPTransport()
    # httpx exposes no network_backend option, so set it on the pool it built. That is
    # private API; tests assert it holds, so an httpx upgrade that moves it fails loudly
    # rather than silently dropping the guard.
    transport._pool._network_backend = _PublicOnlyBackend()
    return httpx.Client(
        transport=transport,
        # Proxy variables would route requests through mounts that bypass the transport.
        trust_env=False,
        follow_redirects=False,
        timeout=30.0,
        headers={
            "User-Agent": settings.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        },
    )


def _fetch(settings: Settings, url: str) -> httpx.Response:
    """GET `url`, following up to MAX_REDIRECTS redirects and checking every hop."""
    try:
        target = httpx.URL(url)
    except httpx.InvalidURL as exc:
        raise ExtractionError(f"not a valid URL: {url}") from exc
    with _build_client(settings) as client:
        request = client.build_request("GET", target)
        for _ in range(MAX_REDIRECTS + 1):
            _check_url(request.url)
            resp = client.send(request)
            if not resp.is_redirect:
                resp.read()
                return resp
            request = resp.next_request
            resp.close()
            if request is None:  # a redirect status with no usable Location
                raise ExtractionError(f"{url} redirected without a location")
    raise ExtractionError(f"{url} redirected more than {MAX_REDIRECTS} times")


def extract_url(settings: Settings, url: str) -> Document:
    """Fetch and extract an article.

    On the User-Agent: identifying scribe honestly, with contact info, works *better* than
    spoofing a browser. Measured against Wikipedia:

        Mozilla/5.0 (... Chrome/131 ...)                      -> 403, bot-policy notice
        scribe/0.1 (https://meklab.net; <contact>) python-httpx -> 200

    Wikimedia's robot policy asks automated clients to declare themselves and provide a
    contact address; a generic browser string reads as an evasive bot and is refused. Keep
    this descriptive.

    Links come from chat, so they are untrusted: only http(s) is fetched, and every hop,
    redirects included, must resolve to public addresses (see _PublicOnlyBackend). A
    refusal raises BlockedAddressError, an ExtractionError, which reaches the user like
    any other failed link.
    """
    try:
        resp = _fetch(settings, url)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise ExtractionError(f"could not fetch {url}: {exc}") from exc

    text = trafilatura.extract(
        resp.text,
        output_format="markdown",
        include_links=True,
        include_tables=True,
        with_metadata=False,
    )
    if not text or not text.strip():
        raise ExtractionError(
            f"no article content found at {url} — the page may be JS-rendered or paywalled"
        )

    meta = trafilatura.extract_metadata(resp.text)
    title = getattr(meta, "title", None) if meta else None

    return Document(
        source=url,
        kind="link",
        title=title or url,
        pages=[Page(number=1, text=text.strip(), method=Method.WEB)],
    )
