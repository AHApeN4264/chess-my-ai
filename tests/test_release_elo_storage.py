from inner_elo import load_state, record_game_result_full


def test_result_replay_is_idempotent_across_storage_reads(tmp_path, monkeypatch):
    monkeypatch.setenv('CHESS_ELO_DIR', str(tmp_path / 'profile'))
    result = dict(result='1-0', side='white', game_key='test:confirmed-game')
    assert record_game_result_full(**result)
    first = load_state()
    assert first['games'] == 1
    assert not record_game_result_full(**result)
    assert load_state() == first
    assert (tmp_path / 'profile' / 'inner_elo.json').is_file()
