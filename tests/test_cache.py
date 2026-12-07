from pathlib import Path

from litgap.cache import Cache


def test_set_and_get(tmp_path: Path) -> None:
    cache = Cache(path=tmp_path / "c.db")
    cache.set("k", "v")
    assert cache.get("k") == "v"
    cache.close()


def test_expiry(tmp_path: Path) -> None:
    cache = Cache(path=tmp_path / "c.db", ttl_seconds=0)
    cache.set("k", "v")
    assert cache.get("k") is None
    cache.close()


def test_disabled_cache_is_noop(tmp_path: Path) -> None:
    cache = Cache(path=tmp_path / "c.db", enabled=False)
    cache.set("k", "v")
    assert cache.get("k") is None
    cache.close()


def test_clear_and_info(tmp_path: Path) -> None:
    cache = Cache(path=tmp_path / "c.db")
    cache.set("a", "1")
    cache.set("b", "2")
    info = cache.info()
    assert info["entries"] == 2
    assert cache.clear() == 2
    assert cache.info()["entries"] == 0
    cache.close()
