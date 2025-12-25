from narrative_system.sampling.entropy import EntropyController


def test_entropy_controller_schedule():
    controller = EntropyController(window=3)
    controller.record([0.9, 0.1])
    params = controller.schedule_parameters()
    assert "temperature" in params
    assert "entropy" in params
