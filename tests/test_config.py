from rice_classifier.config import CLASS_NAMES, IMAGE_SIZE


def test_project_configuration():
    assert len(CLASS_NAMES) == 5
    assert IMAGE_SIZE == (128, 128)
