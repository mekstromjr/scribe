"""SSRF guard for link extraction. No network: DNS and HTTP are both stubbed.

The "public" addresses are well-known global ones: documentation ranges such as the
TEST-NET blocks are deliberately *not* global, so they cannot stand in for a public host.
Non-public addresses use loopback, link-local, IPv6 unique-local and similar generic
values.
"""

from __future__ import annotations

import socket

import httpcore
import httpx
import pytest

from scribe.config import Settings
from scribe.extract import web
from scribe.extract.web import BlockedAddressError, ExtractionError, extract_url

PUBLIC_V4 = "8.8.8.8"
PUBLIC_V6 = "2606:4700::1"
PRIVATE_V6 = "fd00::5"  # IPv6 unique-local, the v6 counterpart of a private LAN range

ARTICLE = (
    "<html><head><title>A Public Article</title></head><body><article>"
    + "<p>This is a perfectly ordinary article body with enough words to extract.</p>" * 20
    + "</article></body></html>"
)


@pytest.fixture
def settings() -> Settings:
    return Settings()


def fake_dns(monkeypatch, table: dict[str, list[str]]) -> list[str]:
    """Route web._resolve through `table`; returns the list of hosts looked up."""
    lookups: list[str] = []

    def resolve(host: str, port: int) -> list[str]:
        lookups.append(host)
        # An IP literal resolves to itself, as getaddrinfo would.
        return table.get(host, [host])

    monkeypatch.setattr(web, "_resolve", resolve)
    return lookups


def must_not_connect(*args, **kwargs):
    raise AssertionError("a socket was opened")


def mock_http(monkeypatch, handler) -> list[httpx.URL]:
    """Swap the real transport for a MockTransport; returns the URLs requested.

    MockTransport bypasses _PublicOnlyBackend, so these tests exercise the per-hop check.
    The backend has its own tests below.
    """
    requested: list[httpx.URL] = []
    real_build = web._build_client

    def build(settings):
        client = real_build(settings)

        def recording(request: httpx.Request) -> httpx.Response:
            requested.append(request.url)
            return handler(request)

        client._transport = httpx.MockTransport(recording)
        return client

    monkeypatch.setattr(web, "_build_client", build)
    return requested


class TestPerHopCheck:
    def test_public_url_is_fetched(self, monkeypatch, settings):
        fake_dns(monkeypatch, {"news.example.com": [PUBLIC_V4, PUBLIC_V6]})
        requested = mock_http(monkeypatch, lambda r: httpx.Response(200, html=ARTICLE))

        doc = extract_url(settings, "https://news.example.com/story")

        assert [str(u) for u in requested] == ["https://news.example.com/story"]
        assert doc.title == "A Public Article"
        assert "ordinary article body" in doc.pages[0].text

    @pytest.mark.parametrize(
        "url",
        [
            "http://127.0.0.1/",
            "http://localhost:8080/admin",
            "http://[::1]/",
            f"http://[{PRIVATE_V6}]/",
            "http://169.254.169.254/latest/meta-data/",
            "http://[fe80::1]/",
            "http://[::ffff:127.0.0.1]/",
            "http://0.0.0.0/",
            "http://198.18.0.1/",  # benchmarking range: not private, still not global
        ],
    )
    def test_non_public_destination_is_refused(self, monkeypatch, settings, url):
        fake_dns(monkeypatch, {"localhost": ["127.0.0.1", "::1"]})
        requested = mock_http(monkeypatch, lambda r: httpx.Response(200, html=ARTICLE))

        with pytest.raises(BlockedAddressError, match="non-public address"):
            extract_url(settings, url)
        assert requested == []

    def test_multicast_is_refused(self, monkeypatch, settings):
        # ipaddress counts most multicast as global, so it needs its own check.
        fake_dns(monkeypatch, {})
        mock_http(monkeypatch, lambda r: httpx.Response(200, html=ARTICLE))
        with pytest.raises(BlockedAddressError):
            extract_url(settings, "http://224.0.0.1/")

    def test_hostname_with_any_private_record_is_refused(self, monkeypatch, settings):
        fake_dns(monkeypatch, {"mixed.example.com": [PUBLIC_V4, PRIVATE_V6]})
        requested = mock_http(monkeypatch, lambda r: httpx.Response(200, html=ARTICLE))

        with pytest.raises(BlockedAddressError):
            extract_url(settings, "https://mixed.example.com/")
        assert requested == []

    def test_redirect_from_public_to_private_is_refused(self, monkeypatch, settings):
        fake_dns(monkeypatch, {
            "short.example.com": [PUBLIC_V4],
            "router.internal.example": [PRIVATE_V6],
        })

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "short.example.com":
                return httpx.Response(302, headers={"Location": "http://router.internal.example/"})
            return httpx.Response(200, html=ARTICLE)

        requested = mock_http(monkeypatch, handler)

        with pytest.raises(BlockedAddressError):
            extract_url(settings, "https://short.example.com/x")
        assert [u.host for u in requested] == ["short.example.com"]

    def test_relative_redirect_is_resolved_and_checked(self, monkeypatch, settings):
        fake_dns(monkeypatch, {"a.example.com": [PUBLIC_V4]})

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/start":
                return httpx.Response(302, headers={"Location": "/final"})
            return httpx.Response(200, html=ARTICLE)

        requested = mock_http(monkeypatch, handler)
        extract_url(settings, "https://a.example.com/start")
        assert [str(u) for u in requested] == [
            "https://a.example.com/start", "https://a.example.com/final",
        ]

    def test_redirect_between_public_hosts_is_followed(self, monkeypatch, settings):
        fake_dns(monkeypatch, {"a.example.com": [PUBLIC_V4], "b.example.com": [PUBLIC_V6]})

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "a.example.com":
                return httpx.Response(301, headers={"Location": "https://b.example.com/final"})
            return httpx.Response(200, html=ARTICLE)

        requested = mock_http(monkeypatch, handler)

        doc = extract_url(settings, "https://a.example.com/start")
        assert [u.host for u in requested] == ["a.example.com", "b.example.com"]
        assert doc.title == "A Public Article"

    def test_redirect_loop_is_bounded(self, monkeypatch, settings):
        fake_dns(monkeypatch, {"loop.example.com": [PUBLIC_V4]})
        requested = mock_http(
            monkeypatch,
            lambda r: httpx.Response(302, headers={"Location": "https://loop.example.com/again"}),
        )

        with pytest.raises(ExtractionError, match="redirected more than"):
            extract_url(settings, "https://loop.example.com/")
        assert len(requested) == web.MAX_REDIRECTS + 1

    @pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://ftp.example.com/x",
                                     "gopher://example.com/"])
    def test_non_http_scheme_is_refused(self, monkeypatch, settings, url):
        lookups = fake_dns(monkeypatch, {})
        requested = mock_http(monkeypatch, lambda r: httpx.Response(200, html=ARTICLE))

        with pytest.raises(BlockedAddressError, match="refusing to fetch"):
            extract_url(settings, url)
        assert requested == [] and lookups == []

    def test_redirect_to_non_http_scheme_is_refused(self, monkeypatch, settings):
        fake_dns(monkeypatch, {"a.example.com": [PUBLIC_V4]})
        requested = mock_http(
            monkeypatch,
            lambda r: httpx.Response(302, headers={"Location": "file:///etc/passwd"}),
        )

        with pytest.raises(ExtractionError):
            extract_url(settings, "https://a.example.com/")
        assert len(requested) == 1

    def test_refusal_message_does_not_echo_the_address(self, monkeypatch, settings):
        # The message is posted back into the chat thread.
        fake_dns(monkeypatch, {"internal.example": [PRIVATE_V6]})
        mock_http(monkeypatch, lambda r: httpx.Response(200, html=ARTICLE))

        with pytest.raises(BlockedAddressError) as info:
            extract_url(settings, "http://internal.example/")
        assert PRIVATE_V6 not in str(info.value)

    def test_unresolvable_host_is_an_extraction_error(self, monkeypatch, settings):
        def resolve(host, port):
            raise socket.gaierror(8, "nodename nor servname provided")

        monkeypatch.setattr(web, "_resolve", resolve)
        with pytest.raises(ExtractionError, match="could not resolve"):
            extract_url(settings, "https://does-not-exist.example.com/")


class TestConnectTimeBackend:
    """_PublicOnlyBackend is the enforcement point: it checks at the lookup that decides
    where the socket goes, so DNS rebinding between the pre-flight check and the connect
    cannot slip through."""

    def test_real_client_uses_the_guarded_backend(self, settings):
        # Guards the private-attribute wiring against an httpx/httpcore upgrade.
        client = web._build_client(settings)
        try:
            assert isinstance(client._transport._pool._network_backend, web._PublicOnlyBackend)
            assert client.follow_redirects is False
            assert client._trust_env is False
            assert not client._mounts  # no proxy mounts that would bypass the transport
        finally:
            client.close()

    def test_backend_refuses_private_before_connecting(self, monkeypatch):
        fake_dns(monkeypatch, {"internal.example": [PRIVATE_V6]})
        monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", must_not_connect)
        with pytest.raises(BlockedAddressError):
            web._PublicOnlyBackend().connect_tcp("internal.example", 80)

    def test_backend_connects_to_the_checked_address(self, monkeypatch):
        fake_dns(monkeypatch, {"news.example.com": [PUBLIC_V4]})
        calls = []

        def record(self, host, port, **kwargs):
            calls.append((host, port))
            return object()

        monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", record)
        web._PublicOnlyBackend().connect_tcp("news.example.com", 443)
        assert calls == [(PUBLIC_V4, 443)]

    def test_dns_rebinding_is_caught_at_connect(self, monkeypatch, settings):
        """The pre-flight lookup sees a public address; the connect-time lookup sees a
        private one. The request must be refused, through the real transport."""
        answers = iter([[PUBLIC_V4], ["127.0.0.1"]])
        monkeypatch.setattr(web, "_resolve", lambda host, port: next(answers))
        monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", must_not_connect)

        with pytest.raises(BlockedAddressError):
            extract_url(settings, "http://rebind.example.com/")

    def test_refusal_propagates_through_real_transport(self, monkeypatch, settings):
        """Through the real client, the backend's refusal surfaces from extract_url as an
        ExtractionError, not wrapped or swallowed by httpx's exception mapping."""
        monkeypatch.setattr(web, "_check_url", lambda url: None)  # only the backend checks
        fake_dns(monkeypatch, {"internal.example": [PRIVATE_V6]})
        monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", must_not_connect)

        with pytest.raises(ExtractionError, match="non-public address"):
            extract_url(settings, "http://internal.example/")
