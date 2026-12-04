import pytest

from tiny_omni_decision.librispeech_splits import validate_librispeech_training_source


@pytest.mark.parametrize(
    "manifest",
    [
        {
            "source": "OpenSLR SLR12 LibriSpeech train-clean-100",
            "archive_md5": "2a93770f6d5c6c964bc36631d331a522",
            "archive_sha256": "d4ddd1d5a6ab303066f14971d768ee43278a5f2a0aa43dc716b0e64ecbbbf6e2",
            "source_license": "CC BY 4.0",
        },
        {
            "source": "OpenSLR SLR12 LibriSpeech train-clean-360",
            "archive_md5": "c0e676e450a7ff2f54aeade5171606fa",
            "archive_sha256": "146a56496217e96c14334a160df97fffedd6e0a04e66b9c5af0d40be3c792ecf",
            "source_license": "CC BY 4.0 (OpenSLR SLR12)",
        },
    ],
)
def test_accepts_only_pinned_open_slr_splits(manifest: dict[str, str]) -> None:
    validate_librispeech_training_source(manifest)


@pytest.mark.parametrize(
    "field,value",
    [
        ("archive_md5", "0" * 32),
        ("archive_sha256", "0" * 64),
        ("source_license", "unknown"),
        ("source", "OpenSLR SLR12 LibriSpeech train-clean-360-unverified"),
    ],
)
def test_rejects_unpinned_or_changed_source_metadata(field: str, value: str) -> None:
    manifest = {
        "source": "OpenSLR SLR12 LibriSpeech train-clean-360",
        "archive_md5": "c0e676e450a7ff2f54aeade5171606fa",
        "archive_sha256": "146a56496217e96c14334a160df97fffedd6e0a04e66b9c5af0d40be3c792ecf",
        "source_license": "CC BY 4.0 (OpenSLR SLR12)",
    }
    manifest[field] = value
    with pytest.raises(ValueError):
        validate_librispeech_training_source(manifest)
