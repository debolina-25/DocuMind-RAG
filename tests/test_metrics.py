
import pytest

from app.rag.metrics import entropy, information_gain


PLAY_TENNIS = [
    {"Outlook": "Sunny", "Temperature": "Hot", "Humidity": "High", "Wind": "Weak", "Play": "No"},
    {"Outlook": "Sunny", "Temperature": "Hot", "Humidity": "High", "Wind": "Strong", "Play": "No"},
    {"Outlook": "Overcast", "Temperature": "Hot", "Humidity": "High", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Rain", "Temperature": "Mild", "Humidity": "High", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Rain", "Temperature": "Cool", "Humidity": "Normal", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Rain", "Temperature": "Cool", "Humidity": "Normal", "Wind": "Strong", "Play": "No"},
    {"Outlook": "Overcast", "Temperature": "Cool", "Humidity": "Normal", "Wind": "Strong", "Play": "Yes"},
    {"Outlook": "Sunny", "Temperature": "Mild", "Humidity": "High", "Wind": "Weak", "Play": "No"},
    {"Outlook": "Sunny", "Temperature": "Cool", "Humidity": "Normal", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Rain", "Temperature": "Mild", "Humidity": "Normal", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Sunny", "Temperature": "Mild", "Humidity": "Normal", "Wind": "Strong", "Play": "Yes"},
    {"Outlook": "Overcast", "Temperature": "Mild", "Humidity": "High", "Wind": "Strong", "Play": "Yes"},
    {"Outlook": "Overcast", "Temperature": "Hot", "Humidity": "Normal", "Wind": "Weak", "Play": "Yes"},
    {"Outlook": "Rain", "Temperature": "Mild", "Humidity": "High", "Wind": "Strong", "Play": "No"},
]


def test_entropy():
    labels = [row["Play"] for row in PLAY_TENNIS]
    assert entropy(labels) == pytest.approx(0.9403, abs=0.0001)


@pytest.mark.parametrize(
    "attribute, expected",
    [
        ("Outlook", 0.2467),
        ("Temperature", 0.0292),
        ("Humidity", 0.1518),
        ("Wind", 0.0481),
    ],
)
def test_information_gain(attribute, expected):
    result = information_gain(PLAY_TENNIS, "Play", attribute)
    assert result == pytest.approx(expected, abs=0.0001)


def test_entropy_rejects_empty_data():
    with pytest.raises(ValueError):
        entropy([])


def test_information_gain_rejects_empty_data():
    with pytest.raises(ValueError):
        information_gain([], "Play", "Outlook")

from app.rag.metrics import analyze_information_gain


def test_analyze_information_gain():
    result = analyze_information_gain(
        records=PLAY_TENNIS,
        target="Play",
        attributes=["Outlook", "Temperature", "Humidity", "Wind"],
    )

    assert result["record_count"] == 14
    assert result["class_counts"] == {"No": 5, "Yes": 9}

    assert result["entropy"] == pytest.approx(0.9403, abs=0.0001)

    assert result["information_gain"]["Outlook"] == pytest.approx(
        0.2467, abs=0.0001
    )
