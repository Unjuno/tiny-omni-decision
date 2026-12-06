from scripts.pretrained_reuse.audit_muvs_train_metadata_quality import venue_date_group


def test_naperville_event_names_share_venue_date_proxy():
    train = "naperville_kids_soccer_match_20240608"
    test = "naperville_little_kids_match_20240608"

    assert venue_date_group(train) == ("naperville", "20240608")
    assert venue_date_group(test) == venue_date_group(train)


def test_different_event_dates_do_not_share_venue_date_proxy():
    train = "chicagoFire_vs_charlotteFC_20240515"
    test = "ChicagoFireFC_vs_AtlantaUnited_20240727"

    assert venue_date_group(train) == ("chicago", "20240515")
    assert venue_date_group(test) == ("chicago", "20240727")
    assert venue_date_group(train) != venue_date_group(test)


def test_unknown_event_venue_fails_closed():
    assert venue_date_group("unknown_event_20240608") is None
