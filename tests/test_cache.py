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
