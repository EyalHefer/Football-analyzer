from football_analyzer.tracking import Role, roles_by_class_id


def test_football_model_keeps_only_people():
    names = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
    assert roles_by_class_id(names) == {1: Role.GOALKEEPER, 2: Role.PLAYER, 3: Role.REFEREE}


def test_general_model_treats_every_person_as_a_player():
    names = {0: "person", 2: "car", 32: "sports ball"}
    assert roles_by_class_id(names) == {0: Role.PLAYER}
