from football_analyzer.tracking import Role, roles_by_class_id


def test_football_model_classes_map_to_all_roles():
    names = {0: "ball", 1: "goalkeeper", 2: "player", 3: "referee"}
    assert roles_by_class_id(names) == {
        0: Role.BALL,
        1: Role.GOALKEEPER,
        2: Role.PLAYER,
        3: Role.REFEREE,
    }


def test_general_model_keeps_only_people_and_ball():
    names = {0: "person", 2: "car", 32: "sports ball"}
    assert roles_by_class_id(names) == {0: Role.PLAYER, 32: Role.BALL}
