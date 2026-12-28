import pytest

from whisper.project_bundles import _name


@pytest.mark.parametrize("name", ["archive/data?.txt", "archive/report*.txt", "archive/a\"b", "archive/track|name",
                                  "archive/<table>", "archive/line\nbreak", "archive/tab\tname"])
def test_bundle_names_reject_nonportable_windows_characters(name):
    with pytest.raises(ValueError, match="Non-portable"):
        _name(name)


def test_localized_bundle_filenames_remain_portable():
    assert _name("archive/état 日本語.txt") == "archive/état 日本語.txt"
