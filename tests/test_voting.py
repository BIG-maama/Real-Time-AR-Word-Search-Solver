from ar_wordsearch.voting import Voter
from .helpers_b import reading_from

def test_majority_changed_and_new_sheet():
    voter = Voter()
    for rows in (["AB"], ["AB"], ["AC"], ["AB"]):
        voter.add(reading_from(rows))
    assert voter.stable and voter.result().cells[0][1].letter == "B" and voter.changed
    voter.result()
    assert not voter.changed
    assert voter.is_new_sheet(reading_from(["XY"]))

def test_covered_cells_ignored():
    voter = Voter()
    voter.add(reading_from(["AB"]))
    voter.add(reading_from(["ZB"]), covered={(0, 0)})
    assert voter.result().cells[0][0].letter == "A"
