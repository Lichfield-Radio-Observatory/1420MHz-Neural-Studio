# Milky Way HI analysis (LRO-H1 / Ptarmigan Array) - V1.3_171226 - Andrew Thornett, with the assistance of Claude AI (Anthropic)
"""Version of the Milky Way HI pipeline. Every program carries VERSION_RELEASE in its first line;
reports and other outputs get VERSION + the date they were made (DDMMYY) at the end of the name."""
import datetime

VERSION = "V1.3"
RELEASE_DATE = "171226"                      # DDMMYY
VERSION_RELEASE = f"{VERSION}_{RELEASE_DATE}"


def today():
    return datetime.date.today().strftime("%d%m%y")


def tag(date=None):
    """e.g. 'V1.2_121226': appended to the names of reports and other outputs."""
    return f"{VERSION}_{date or today()}"
