"""`run_monitor`: experiments that read one another are one group, the rest join by name."""

from core.api.experiment_groups import groups


def test_linked_experiments_are_one_group_named_by_what_they_share() -> None:
    found = groups({"wake-lines-00000001": (), "wake-noise-00000002": (), "jarvis-wake-00000003": ("wake-lines-00000001", "wake-noise-00000002"),
                    "check-00000004": ("jarvis-wake-00000003", "deleted-00000009")})
    assert set(found.values()) == {"wake"} and len(found) == 4


def test_unlinked_experiments_join_by_name() -> None:
    found = groups({"route-data-00000001": (), "route-sft-00000002": ("route-data-00000001",), "route-old-00000003": (), "router-00000004": (),
                    "small-llms-00000005": (), "small-llms-pilot-00000006": (), "small-talk-00000007": ()})
    assert found == {"route-data-00000001": "route", "route-sft-00000002": "route", "route-old-00000003": "route", "router-00000004": "router",
                     "small-llms-00000005": "small-llms", "small-llms-pilot-00000006": "small-llms", "small-talk-00000007": "small-talk"}
    assert groups({}) == {}
