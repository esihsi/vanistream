from vanistream.cache import AudioCache, CacheKeySpec


def test_cache_hit_miss_and_key_sensitivity(tmp_path):
    cache = AudioCache(tmp_path / "cache")
    spec = CacheKeySpec(
        model="bulbul:v4-flash",
        speaker="aparna_hi_customer",
        language_code="hi-IN",
        text="नमस्ते",
        pace=1.0,
    )
    assert cache.get(spec) is None
    cache.put(spec, b"wav-data-1")
    assert cache.get(spec) == b"wav-data-1"
    assert cache.stats()["hits"] == 1
    assert cache.stats()["misses"] == 1
    assert cache.hit_rate == 0.5

    # Changing pace or dict_id must miss
    spec_fast = CacheKeySpec(
        model="bulbul:v4-flash",
        speaker="aparna_hi_customer",
        language_code="hi-IN",
        text="नमस्ते",
        pace=1.2,
    )
    assert spec_fast.digest() != spec.digest()
    assert cache.get(spec_fast) is None


def test_cache_ttl_version_salt_and_lru_order(tmp_path):
    now = [100.0]
    cache = AudioCache(tmp_path / "c2", max_entries=2, max_bytes=4096, ttl_sec=10.0, clock=lambda: now[0])
    s1 = CacheKeySpec(model="m", speaker="s", language_code="hi-IN", text="one", version="v1")
    s2 = CacheKeySpec(model="m", speaker="s", language_code="hi-IN", text="two", version="v1")
    s3 = CacheKeySpec(model="m", speaker="s", language_code="hi-IN", text="three", version="v1")
    s1_v2 = CacheKeySpec(model="m", speaker="s", language_code="hi-IN", text="one", version="v2")
    assert s1.digest() != s1_v2.digest()

    cache.put(s1, b"1111")
    cache.put(s2, b"2222")
    assert cache.get(s1) == b"1111"  # promotes s1 to MRU; s2 is now LRU
    cache.put(s3, b"3333")  # must evict s2, not s1
    assert cache.get(s2) is None
    assert cache.get(s1) == b"1111"
    assert not list((tmp_path / "c2").glob("*.tmp"))

    now[0] += 11.0  # past TTL
    assert cache.get(s1) is None
    assert cache.get(s3) is None
    assert cache.stats()["entries"] == 0


async def test_single_flight_deduplicates_concurrent_synthesis(tmp_path):
    import asyncio
    from tests.test_orchestrator import _make_orch

    orch, client = _make_orch(tmp_path)
    calls = {"n": 0}
    orig_stream = client.tts_stream

    async def _counting_stream(**kwargs):
        calls["n"] += 1
        await asyncio.sleep(0.08)
        return await orig_stream(**kwargs)

    client.tts_stream = _counting_stream
    r1, r2 = await asyncio.gather(
        orch._synthesize_with_cache(
            text="नमस्ते दोस्तों।", model="bulbul:v4-flash", speaker="aparna_hi_customer",
            language_code="hi-IN", prefer_stream=True,
        ),
        orch._synthesize_with_cache(
            text="नमस्ते दोस्तों।", model="bulbul:v4-flash", speaker="aparna_hi_customer",
            language_code="hi-IN", prefer_stream=True,
        ),
    )
    assert calls["n"] == 1
    assert sorted([r1[1], r2[1]]) == [False, True]
    assert orch._synth_locks == {}

