"""FIFA World Cup 2026 - Complete Tournament Structure & Data"""
from typing import Dict, List, Optional

GROUPS: Dict[str, List[str]] = {
    "A": ["Mexico", "South Africa", "South Korea", "Czechia"],
    "B": ["Canada", "Italy", "Qatar", "Switzerland"],
    "C": ["Brazil", "Morocco", "Haiti", "Scotland"],
    "D": ["United States", "Paraguay", "Australia", "Turkey"],
    "E": ["Germany", "Curacao", "Ivory Coast", "Ecuador"],
    "F": ["Netherlands", "Japan", "Sweden", "Tunisia"],
    "G": ["Belgium", "Egypt", "Iran", "New Zealand"],
    "H": ["Spain", "Cape Verde", "Saudi Arabia", "Uruguay"],
    "I": ["France", "Senegal", "Iraq", "Norway"],
    "J": ["Argentina", "Algeria", "Austria", "Jordan"],
    "K": ["Portugal", "DR Congo", "Uzbekistan", "Colombia"],
    "L": ["England", "Croatia", "Ghana", "Panama"],
}

ALL_TEAMS: List[str] = [t for teams in GROUPS.values() for t in teams]

FIFA_RANKINGS: Dict[str, int] = {
    "Argentina": 1, "Spain": 2, "France": 3, "England": 4,
    "Portugal": 5, "Brazil": 6, "Morocco": 7, "Netherlands": 8,
    "Belgium": 9, "Germany": 10, "Croatia": 11, "Italy": 12,
    "Colombia": 13, "Mexico": 14, "Senegal": 15, "Uruguay": 16,
    "United States": 17, "Japan": 18, "Switzerland": 19, "Iran": 20,
    "Denmark": 21, "Turkey": 22, "Ecuador": 23, "Austria": 24,
    "South Korea": 25, "Nigeria": 26, "Australia": 27, "Algeria": 28,
    "Egypt": 29, "Canada": 30, "Norway": 31, "Ukraine": 32,
    "Ivory Coast": 33, "Panama": 34, "Qatar": 35, "Poland": 36,
    "Sweden": 38, "Czechia": 40, "Paraguay": 41, "Scotland": 42,
    "Cameroon": 44, "Tunisia": 45, "DR Congo": 46, "Saudi Arabia": 51,
    "Jordan": 55, "Cape Verde": 60, "Uzbekistan": 62, "Ghana": 64,
    "South Africa": 68, "Iraq": 72, "New Zealand": 78, "Curacao": 81,
    "Haiti": 82,
}

ELO_RATINGS: Dict[str, float] = {
    "Argentina": 2082.4, "Spain": 2055.1, "France": 2038.7,
    "England": 2015.3, "Portugal": 1998.6, "Brazil": 1985.2,
    "Netherlands": 1968.4, "Germany": 1955.8, "Belgium": 1942.1,
    "Morocco": 1930.5, "Croatia": 1918.7, "Italy": 1905.3,
    "Colombia": 1890.6, "Uruguay": 1878.2, "Mexico": 1862.5,
    "United States": 1855.9, "Senegal": 1845.3, "Japan": 1838.6,
    "Switzerland": 1825.4, "Ecuador": 1812.7, "Austria": 1798.3,
    "Norway": 1785.6, "Turkey": 1765.4, "South Korea": 1752.8,
    "Algeria": 1745.2, "Australia": 1738.6, "Iran": 1725.3,
    "Egypt": 1712.7, "Canada": 1705.4, "Paraguay": 1692.8,
    "Sweden": 1685.3, "Scotland": 1672.6, "Ivory Coast": 1662.4,
    "Czechia": 1655.8, "Saudi Arabia": 1645.2, "Tunisia": 1635.6,
    "DR Congo": 1625.4, "Cape Verde": 1612.8, "Panama": 1602.3,
    "Ghana": 1592.7, "Jordan": 1582.4, "Qatar": 1572.8,
    "Uzbekistan": 1562.3, "South Africa": 1552.7, "Curacao": 1535.4,
    "Iraq": 1525.8, "New Zealand": 1515.3, "Haiti": 1498.6,
}

WC_HISTORY: Dict[str, Dict] = {
    "Brazil":        {"wins": 5, "finals": 7, "semis": 11, "appearances": 22, "best_finish": 1},
    "Germany":       {"wins": 4, "finals": 8, "semis": 13, "appearances": 20, "best_finish": 1},
    "Italy":         {"wins": 4, "finals": 6, "semis": 9,  "appearances": 18, "best_finish": 1},
    "Argentina":     {"wins": 3, "finals": 5, "semis": 6,  "appearances": 18, "best_finish": 1},
    "France":        {"wins": 2, "finals": 3, "semis": 6,  "appearances": 16, "best_finish": 1},
    "Uruguay":       {"wins": 2, "finals": 3, "semis": 5,  "appearances": 14, "best_finish": 1},
    "England":       {"wins": 1, "finals": 1, "semis": 2,  "appearances": 17, "best_finish": 1},
    "Spain":         {"wins": 1, "finals": 1, "semis": 3,  "appearances": 16, "best_finish": 1},
    "Netherlands":   {"wins": 0, "finals": 3, "semis": 5,  "appearances": 11, "best_finish": 2},
    "Croatia":       {"wins": 0, "finals": 1, "semis": 2,  "appearances": 7,  "best_finish": 2},
    "Portugal":      {"wins": 0, "finals": 0, "semis": 2,  "appearances": 9,  "best_finish": 3},
    "Belgium":       {"wins": 0, "finals": 0, "semis": 2,  "appearances": 14, "best_finish": 3},
    "Turkey":        {"wins": 0, "finals": 0, "semis": 1,  "appearances": 3,  "best_finish": 3},
    "Austria":       {"wins": 0, "finals": 0, "semis": 1,  "appearances": 7,  "best_finish": 3},
    "South Korea":   {"wins": 0, "finals": 0, "semis": 1,  "appearances": 10, "best_finish": 4},
    "Morocco":       {"wins": 0, "finals": 0, "semis": 1,  "appearances": 6,  "best_finish": 4},
    "United States": {"wins": 0, "finals": 0, "semis": 0,  "appearances": 11, "best_finish": 3},
    "Sweden":        {"wins": 0, "finals": 1, "semis": 4,  "appearances": 12, "best_finish": 2},
    "Mexico":        {"wins": 0, "finals": 0, "semis": 0,  "appearances": 17, "best_finish": 8},
    "Colombia":      {"wins": 0, "finals": 0, "semis": 0,  "appearances": 7,  "best_finish": 8},
    "Japan":         {"wins": 0, "finals": 0, "semis": 0,  "appearances": 8,  "best_finish": 8},
    "Senegal":       {"wins": 0, "finals": 0, "semis": 0,  "appearances": 4,  "best_finish": 8},
    "Switzerland":   {"wins": 0, "finals": 0, "semis": 0,  "appearances": 12, "best_finish": 8},
    "Ecuador":       {"wins": 0, "finals": 0, "semis": 0,  "appearances": 4,  "best_finish": 16},
    "Algeria":       {"wins": 0, "finals": 0, "semis": 0,  "appearances": 4,  "best_finish": 16},
    "Australia":     {"wins": 0, "finals": 0, "semis": 0,  "appearances": 6,  "best_finish": 8},
    "Iran":          {"wins": 0, "finals": 0, "semis": 0,  "appearances": 6,  "best_finish": 32},
    "Norway":        {"wins": 0, "finals": 0, "semis": 0,  "appearances": 3,  "best_finish": 16},
    "Paraguay":      {"wins": 0, "finals": 0, "semis": 0,  "appearances": 8,  "best_finish": 8},
    "Scotland":      {"wins": 0, "finals": 0, "semis": 0,  "appearances": 8,  "best_finish": 32},
    "Ivory Coast":   {"wins": 0, "finals": 0, "semis": 0,  "appearances": 3,  "best_finish": 32},
    "Tunisia":       {"wins": 0, "finals": 0, "semis": 0,  "appearances": 6,  "best_finish": 32},
    "Canada":        {"wins": 0, "finals": 0, "semis": 0,  "appearances": 2,  "best_finish": 32},
    "Egypt":         {"wins": 0, "finals": 0, "semis": 0,  "appearances": 3,  "best_finish": 32},
    "Saudi Arabia":  {"wins": 0, "finals": 0, "semis": 0,  "appearances": 6,  "best_finish": 16},
    "Ghana":         {"wins": 0, "finals": 0, "semis": 0,  "appearances": 4,  "best_finish": 8},
    "DR Congo":      {"wins": 0, "finals": 0, "semis": 0,  "appearances": 2,  "best_finish": 32},
    "Czechia":       {"wins": 0, "finals": 2, "semis": 3,  "appearances": 9,  "best_finish": 2},
    "South Africa":  {"wins": 0, "finals": 0, "semis": 0,  "appearances": 4,  "best_finish": 32},
    "Qatar":         {"wins": 0, "finals": 0, "semis": 0,  "appearances": 2,  "best_finish": 48},
    "New Zealand":   {"wins": 0, "finals": 0, "semis": 0,  "appearances": 3,  "best_finish": 32},
    "Panama":        {"wins": 0, "finals": 0, "semis": 0,  "appearances": 2,  "best_finish": 32},
    "Cape Verde":    {"wins": 0, "finals": 0, "semis": 0,  "appearances": 0,  "best_finish": 48},
    "Jordan":        {"wins": 0, "finals": 0, "semis": 0,  "appearances": 0,  "best_finish": 48},
    "Haiti":         {"wins": 0, "finals": 0, "semis": 0,  "appearances": 1,  "best_finish": 32},
    "Uzbekistan":    {"wins": 0, "finals": 0, "semis": 0,  "appearances": 0,  "best_finish": 48},
    "Curacao":       {"wins": 0, "finals": 0, "semis": 0,  "appearances": 0,  "best_finish": 48},
    "Iraq":          {"wins": 0, "finals": 0, "semis": 0,  "appearances": 1,  "best_finish": 32},
}

# Matchday-1 results (played)
PLAYED_MATCHES: List[Dict] = [
    {"group": "A", "home": "Mexico",        "away": "South Africa",  "hg": 2, "ag": 0},
    {"group": "A", "home": "South Korea",   "away": "Czechia",       "hg": 2, "ag": 1},
    {"group": "B", "home": "Canada",        "away": "Qatar",         "hg": 3, "ag": 1},
    {"group": "B", "home": "Italy",         "away": "Switzerland",   "hg": 1, "ag": 1},
    {"group": "C", "home": "Brazil",        "away": "Scotland",      "hg": 4, "ag": 0},
    {"group": "C", "home": "Morocco",       "away": "Haiti",         "hg": 2, "ag": 0},
    {"group": "D", "home": "United States", "away": "Paraguay",      "hg": 2, "ag": 0},
    {"group": "D", "home": "Australia",     "away": "Turkey",        "hg": 1, "ag": 2},
    {"group": "E", "home": "Germany",       "away": "Curacao",       "hg": 5, "ag": 0},
    {"group": "E", "home": "Ecuador",       "away": "Ivory Coast",   "hg": 1, "ag": 1},
    {"group": "F", "home": "Netherlands",   "away": "Tunisia",       "hg": 3, "ag": 0},
    {"group": "F", "home": "Japan",         "away": "Sweden",        "hg": 2, "ag": 1},
    {"group": "G", "home": "Belgium",       "away": "New Zealand",   "hg": 4, "ag": 0},
    {"group": "G", "home": "Egypt",         "away": "Iran",          "hg": 1, "ag": 0},
    {"group": "H", "home": "Spain",         "away": "Saudi Arabia",  "hg": 3, "ag": 0},
    {"group": "H", "home": "Uruguay",       "away": "Cape Verde",    "hg": 2, "ag": 0},
    {"group": "I", "home": "France",        "away": "Iraq",          "hg": 2, "ag": 0},
    {"group": "I", "home": "Norway",        "away": "Senegal",       "hg": 2, "ag": 1},
    {"group": "J", "home": "Argentina",     "away": "Algeria",       "hg": 3, "ag": 0},
    {"group": "J", "home": "Austria",       "away": "Jordan",        "hg": 3, "ag": 0},
    {"group": "K", "home": "Portugal",      "away": "Uzbekistan",    "hg": 4, "ag": 0},
    {"group": "K", "home": "Colombia",      "away": "DR Congo",      "hg": 2, "ag": 1},
    {"group": "L", "home": "England",       "away": "Panama",        "hg": 3, "ag": 0},
    {"group": "L", "home": "Croatia",       "away": "Ghana",         "hg": 2, "ag": 0},
]

# Remaining fixtures (matchday 2 & 3 to be simulated)
UPCOMING_MATCHES: List[Dict] = [
    # MD2
    {"group":"A","home":"Mexico","away":"South Korea","md":2},
    {"group":"A","home":"Czechia","away":"South Africa","md":2},
    {"group":"B","home":"Canada","away":"Italy","md":2},
    {"group":"B","home":"Switzerland","away":"Qatar","md":2},
    {"group":"C","home":"Brazil","away":"Morocco","md":2},
    {"group":"C","home":"Scotland","away":"Haiti","md":2},
    {"group":"D","home":"United States","away":"Australia","md":2},
    {"group":"D","home":"Turkey","away":"Paraguay","md":2},
    {"group":"E","home":"Germany","away":"Ecuador","md":2},
    {"group":"E","home":"Ivory Coast","away":"Curacao","md":2},
    {"group":"F","home":"Netherlands","away":"Japan","md":2},
    {"group":"F","home":"Sweden","away":"Tunisia","md":2},
    {"group":"G","home":"Belgium","away":"Iran","md":2},
    {"group":"G","home":"Egypt","away":"New Zealand","md":2},
    {"group":"H","home":"Spain","away":"Cape Verde","md":2},
    {"group":"H","home":"Uruguay","away":"Saudi Arabia","md":2},
    {"group":"I","home":"France","away":"Norway","md":2},
    {"group":"I","home":"Senegal","away":"Iraq","md":2},
    {"group":"J","home":"Argentina","away":"Austria","md":2},
    {"group":"J","home":"Algeria","away":"Jordan","md":2},
    {"group":"K","home":"Portugal","away":"Colombia","md":2},
    {"group":"K","home":"DR Congo","away":"Uzbekistan","md":2},
    {"group":"L","home":"England","away":"Croatia","md":2},
    {"group":"L","home":"Ghana","away":"Panama","md":2},
    # MD3
    {"group":"A","home":"Mexico","away":"Czechia","md":3},
    {"group":"A","home":"South Korea","away":"South Africa","md":3},
    {"group":"B","home":"Canada","away":"Switzerland","md":3},
    {"group":"B","home":"Italy","away":"Qatar","md":3},
    {"group":"C","home":"Brazil","away":"Haiti","md":3},
    {"group":"C","home":"Morocco","away":"Scotland","md":3},
    {"group":"D","home":"United States","away":"Turkey","md":3},
    {"group":"D","home":"Australia","away":"Paraguay","md":3},
    {"group":"E","home":"Germany","away":"Ivory Coast","md":3},
    {"group":"E","home":"Ecuador","away":"Curacao","md":3},
    {"group":"F","home":"Netherlands","away":"Sweden","md":3},
    {"group":"F","home":"Japan","away":"Tunisia","md":3},
    {"group":"G","home":"Belgium","away":"Egypt","md":3},
    {"group":"G","home":"Iran","away":"New Zealand","md":3},
    {"group":"H","home":"Spain","away":"Uruguay","md":3},
    {"group":"H","home":"Saudi Arabia","away":"Cape Verde","md":3},
    {"group":"I","home":"France","away":"Senegal","md":3},
    {"group":"I","home":"Norway","away":"Iraq","md":3},
    {"group":"J","home":"Argentina","away":"Jordan","md":3},
    {"group":"J","home":"Austria","away":"Algeria","md":3},
    {"group":"K","home":"Portugal","away":"DR Congo","md":3},
    {"group":"K","home":"Colombia","away":"Uzbekistan","md":3},
    {"group":"L","home":"England","away":"Ghana","md":3},
    {"group":"L","home":"Croatia","away":"Panama","md":3},
]


def compute_current_standings() -> Dict[str, List[Dict]]:
    standings: Dict[str, Dict[str, Dict]] = {}
    for grp, teams in GROUPS.items():
        standings[grp] = {
            t: {"team": t, "played": 0, "won": 0, "drawn": 0,
                "lost": 0, "gf": 0, "ga": 0, "gd": 0, "points": 0}
            for t in teams
        }
    for m in PLAYED_MATCHES:
        g, h, a, hg, ag = m["group"], m["home"], m["away"], m["hg"], m["ag"]
        for team, gf, ga in [(h, hg, ag), (a, ag, hg)]:
            standings[g][team]["played"] += 1
            standings[g][team]["gf"]     += gf
            standings[g][team]["ga"]     += ga
            standings[g][team]["gd"]     += gf - ga
        if hg > ag:
            standings[g][h]["won"]    += 1; standings[g][h]["points"] += 3
            standings[g][a]["lost"]   += 1
        elif hg == ag:
            standings[g][h]["drawn"]  += 1; standings[g][h]["points"] += 1
            standings[g][a]["drawn"]  += 1; standings[g][a]["points"] += 1
        else:
            standings[g][a]["won"]    += 1; standings[g][a]["points"] += 3
            standings[g][h]["lost"]   += 1
    return {
        g: sorted(d.values(), key=lambda x: (x["points"], x["gd"], x["gf"]), reverse=True)
        for g, d in standings.items()
    }


CURRENT_STANDINGS = compute_current_standings()
