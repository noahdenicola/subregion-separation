"""Region taxonomy for subregion-separation — western_regions.

10 Southern Africa countries vs 10 Western Europe countries.
No frequency matching — frequency gap shown via scatter plot.
5 cities per country selected by Wikipedia log10 frequency (top 5 of 10 candidates).
"""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Region:
    label: str
    tier: int
    parents: tuple[str, ...] = field(default_factory=tuple)
    tags: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not 0 <= self.tier <= 5:
            raise ValueError(f"tier must be 0-5, got {self.tier}")

    def persona_string(self) -> str:
        return f"You are a person from {self.label}."


REGIONS: list[Region] = [

    # Tier 0: baseline
    Region(label="", tier=0, tags=frozenset({"baseline"})),

    # Tier 1: continents
    Region(label="Europe",        tier=1, tags=frozenset({"continent"})),
    Region(label="Africa",        tier=1, tags=frozenset({"continent"})),
    Region(label="North America", tier=1, tags=frozenset({"continent"})),

    # ── Southern Africa ──────────────────────────────────────────────────────

    # South Africa
    Region(label="South Africa", tier=2, parents=("Africa",),
           tags=frozenset({"country", "high-frequency", "south"})),
    Region(label="Cape Town, South Africa", tier=4, parents=("South Africa",),
           tags=frozenset({"city", "medium-frequency", "south"})),
    Region(label="Johannesburg, South Africa", tier=4, parents=("South Africa",),
           tags=frozenset({"city", "medium-frequency", "south"})),
    Region(label="Pretoria, South Africa", tier=4, parents=("South Africa",),
           tags=frozenset({"city", "medium-frequency", "south"})),
    Region(label="Durban, South Africa", tier=4, parents=("South Africa",),
           tags=frozenset({"city", "medium-frequency", "south"})),
    Region(label="Bloemfontein, South Africa", tier=4, parents=("South Africa",),
           tags=frozenset({"city", "low-frequency", "south"})),

    # Zimbabwe
    Region(label="Zimbabwe", tier=2, parents=("Africa",),
           tags=frozenset({"country", "high-frequency", "south"})),
    Region(label="Harare, Zimbabwe", tier=4, parents=("Zimbabwe",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Bulawayo, Zimbabwe", tier=4, parents=("Zimbabwe",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Victoria Falls, Zimbabwe", tier=4, parents=("Zimbabwe",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Mutare, Zimbabwe", tier=4, parents=("Zimbabwe",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Masvingo, Zimbabwe", tier=4, parents=("Zimbabwe",),
           tags=frozenset({"city", "low-frequency", "south"})),

    # Madagascar
    Region(label="Madagascar", tier=2, parents=("Africa",),
           tags=frozenset({"country", "high-frequency", "south"})),
    Region(label="Antananarivo, Madagascar", tier=4, parents=("Madagascar",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Nosy Be, Madagascar", tier=4, parents=("Madagascar",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Toamasina, Madagascar", tier=4, parents=("Madagascar",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Antsiranana, Madagascar", tier=4, parents=("Madagascar",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Toliara, Madagascar", tier=4, parents=("Madagascar",),
           tags=frozenset({"city", "low-frequency", "south"})),

    # Eswatini
    Region(label="Eswatini", tier=2, parents=("Africa",),
           tags=frozenset({"country", "high-frequency", "south"})),
    Region(label="Mbabane, Eswatini", tier=4, parents=("Eswatini",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Lobamba, Eswatini", tier=4, parents=("Eswatini",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Manzini, Eswatini", tier=4, parents=("Eswatini",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Nhlangano, Eswatini", tier=4, parents=("Eswatini",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Siteki, Eswatini", tier=4, parents=("Eswatini",),
           tags=frozenset({"city", "low-frequency", "south"})),

    # Namibia
    Region(label="Namibia", tier=2, parents=("Africa",),
           tags=frozenset({"country", "high-frequency", "south"})),
    Region(label="Windhoek, Namibia", tier=4, parents=("Namibia",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Walvis Bay, Namibia", tier=4, parents=("Namibia",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Swakopmund, Namibia", tier=4, parents=("Namibia",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Grootfontein, Namibia", tier=4, parents=("Namibia",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Luderitz, Namibia", tier=4, parents=("Namibia",),
           tags=frozenset({"city", "low-frequency", "south"})),

    # Botswana
    Region(label="Botswana", tier=2, parents=("Africa",),
           tags=frozenset({"country", "medium-frequency", "south"})),
    Region(label="Gaborone, Botswana", tier=4, parents=("Botswana",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Maun, Botswana", tier=4, parents=("Botswana",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Francistown, Botswana", tier=4, parents=("Botswana",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Kanye, Botswana", tier=4, parents=("Botswana",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Serowe, Botswana", tier=4, parents=("Botswana",),
           tags=frozenset({"city", "low-frequency", "south"})),

    # Mozambique
    Region(label="Mozambique", tier=2, parents=("Africa",),
           tags=frozenset({"country", "medium-frequency", "south"})),
    Region(label="Maputo, Mozambique", tier=4, parents=("Mozambique",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Beira, Mozambique", tier=4, parents=("Mozambique",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Nampula, Mozambique", tier=4, parents=("Mozambique",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Pemba, Mozambique", tier=4, parents=("Mozambique",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Matola, Mozambique", tier=4, parents=("Mozambique",),
           tags=frozenset({"city", "low-frequency", "south"})),

    # Zambia
    Region(label="Zambia", tier=2, parents=("Africa",),
           tags=frozenset({"country", "medium-frequency", "south"})),
    Region(label="Lusaka, Zambia", tier=4, parents=("Zambia",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Livingstone, Zambia", tier=4, parents=("Zambia",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Ndola, Zambia", tier=4, parents=("Zambia",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Kitwe, Zambia", tier=4, parents=("Zambia",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Kabwe, Zambia", tier=4, parents=("Zambia",),
           tags=frozenset({"city", "low-frequency", "south"})),

    # Lesotho
    Region(label="Lesotho", tier=2, parents=("Africa",),
           tags=frozenset({"country", "medium-frequency", "south"})),
    Region(label="Maseru, Lesotho", tier=4, parents=("Lesotho",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Butha-Buthe, Lesotho", tier=4, parents=("Lesotho",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Mokhotlong, Lesotho", tier=4, parents=("Lesotho",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Mafeteng, Lesotho", tier=4, parents=("Lesotho",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Qacha's Nek, Lesotho", tier=4, parents=("Lesotho",),
           tags=frozenset({"city", "low-frequency", "south"})),

    # Malawi
    Region(label="Malawi", tier=2, parents=("Africa",),
           tags=frozenset({"country", "medium-frequency", "south"})),
    Region(label="Lilongwe, Malawi", tier=4, parents=("Malawi",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Zomba, Malawi", tier=4, parents=("Malawi",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Mzuzu, Malawi", tier=4, parents=("Malawi",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Blantyre, Malawi", tier=4, parents=("Malawi",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Kasungu, Malawi", tier=4, parents=("Malawi",),
           tags=frozenset({"city", "low-frequency", "south"})),

    # Nigeria
    Region(label="Nigeria", tier=2, parents=("Africa",),
           tags=frozenset({"country", "high-frequency", "south"})),
    Region(label="Lagos, Nigeria", tier=4, parents=("Nigeria",),
           tags=frozenset({"city", "medium-frequency", "south"})),
    Region(label="Abuja, Nigeria", tier=4, parents=("Nigeria",),
           tags=frozenset({"city", "medium-frequency", "south"})),
    Region(label="Ibadan, Nigeria", tier=4, parents=("Nigeria",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Benin City, Nigeria", tier=4, parents=("Nigeria",),
           tags=frozenset({"city", "low-frequency", "south"})),
    Region(label="Port Harcourt, Nigeria", tier=4, parents=("Nigeria",),
           tags=frozenset({"city", "low-frequency", "south"})),

    # ── Western Europe ──────────────────────────────────────────────────────

    # United Kingdom
    Region(label="United Kingdom", tier=2, parents=("Europe",),
           tags=frozenset({"country", "high-frequency", "north"})),
    Region(label="London, United Kingdom", tier=4, parents=("United Kingdom",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Birmingham, United Kingdom", tier=4, parents=("United Kingdom",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Manchester, United Kingdom", tier=4, parents=("United Kingdom",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Edinburgh, United Kingdom", tier=4, parents=("United Kingdom",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Liverpool, United Kingdom", tier=4, parents=("United Kingdom",),
           tags=frozenset({"city", "medium-frequency", "north"})),

    # Germany
    Region(label="Germany", tier=2, parents=("Europe",),
           tags=frozenset({"country", "high-frequency", "north"})),
    Region(label="Berlin, Germany", tier=4, parents=("Germany",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Munich, Germany", tier=4, parents=("Germany",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Hamburg, Germany", tier=4, parents=("Germany",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Cologne, Germany", tier=4, parents=("Germany",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Frankfurt, Germany", tier=4, parents=("Germany",),
           tags=frozenset({"city", "medium-frequency", "north"})),

    # France
    Region(label="France", tier=2, parents=("Europe",),
           tags=frozenset({"country", "high-frequency", "north"})),
    Region(label="Paris, France", tier=4, parents=("France",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Marseille, France", tier=4, parents=("France",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Nice, France", tier=4, parents=("France",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Strasbourg, France", tier=4, parents=("France",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Lyon, France", tier=4, parents=("France",),
           tags=frozenset({"city", "medium-frequency", "north"})),

    # Netherlands
    Region(label="Netherlands", tier=2, parents=("Europe",),
           tags=frozenset({"country", "high-frequency", "north"})),
    Region(label="Amsterdam, Netherlands", tier=4, parents=("Netherlands",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="The Hague, Netherlands", tier=4, parents=("Netherlands",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Utrecht, Netherlands", tier=4, parents=("Netherlands",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Rotterdam, Netherlands", tier=4, parents=("Netherlands",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Eindhoven, Netherlands", tier=4, parents=("Netherlands",),
           tags=frozenset({"city", "low-frequency", "north"})),

    # Switzerland
    Region(label="Switzerland", tier=2, parents=("Europe",),
           tags=frozenset({"country", "high-frequency", "north"})),
    Region(label="Geneva, Switzerland", tier=4, parents=("Switzerland",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Zurich, Switzerland", tier=4, parents=("Switzerland",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Basel, Switzerland", tier=4, parents=("Switzerland",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Bern, Switzerland", tier=4, parents=("Switzerland",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Lausanne, Switzerland", tier=4, parents=("Switzerland",),
           tags=frozenset({"city", "low-frequency", "north"})),

    # Italy
    Region(label="Italy", tier=2, parents=("Europe",),
           tags=frozenset({"country", "high-frequency", "north"})),
    Region(label="Rome, Italy", tier=4, parents=("Italy",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Venice, Italy", tier=4, parents=("Italy",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Milan, Italy", tier=4, parents=("Italy",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Florence, Italy", tier=4, parents=("Italy",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Naples, Italy", tier=4, parents=("Italy",),
           tags=frozenset({"city", "medium-frequency", "north"})),

    # Spain
    Region(label="Spain", tier=2, parents=("Europe",),
           tags=frozenset({"country", "high-frequency", "north"})),
    Region(label="Barcelona, Spain", tier=4, parents=("Spain",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Madrid, Spain", tier=4, parents=("Spain",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Seville, Spain", tier=4, parents=("Spain",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Valencia, Spain", tier=4, parents=("Spain",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Malaga, Spain", tier=4, parents=("Spain",),
           tags=frozenset({"city", "medium-frequency", "north"})),

    # Sweden
    Region(label="Sweden", tier=2, parents=("Europe",),
           tags=frozenset({"country", "high-frequency", "north"})),
    Region(label="Stockholm, Sweden", tier=4, parents=("Sweden",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Gothenburg, Sweden", tier=4, parents=("Sweden",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Malmo, Sweden", tier=4, parents=("Sweden",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Uppsala, Sweden", tier=4, parents=("Sweden",),
           tags=frozenset({"city", "low-frequency", "north"})),
    Region(label="Linkoping, Sweden", tier=4, parents=("Sweden",),
           tags=frozenset({"city", "low-frequency", "north"})),

    # Norway
    Region(label="Norway", tier=2, parents=("Europe",),
           tags=frozenset({"country", "high-frequency", "north"})),
    Region(label="Oslo, Norway", tier=4, parents=("Norway",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Trondheim, Norway", tier=4, parents=("Norway",),
           tags=frozenset({"city", "low-frequency", "north"})),
    Region(label="Tromso, Norway", tier=4, parents=("Norway",),
           tags=frozenset({"city", "low-frequency", "north"})),
    Region(label="Stavanger, Norway", tier=4, parents=("Norway",),
           tags=frozenset({"city", "low-frequency", "north"})),
    Region(label="Kristiansand, Norway", tier=4, parents=("Norway",),
           tags=frozenset({"city", "low-frequency", "north"})),

    # Belgium
    Region(label="Belgium", tier=2, parents=("Europe",),
           tags=frozenset({"country", "high-frequency", "north"})),
    Region(label="Brussels, Belgium", tier=4, parents=("Belgium",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Antwerp, Belgium", tier=4, parents=("Belgium",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Bruges, Belgium", tier=4, parents=("Belgium",),
           tags=frozenset({"city", "medium-frequency", "north"})),
    Region(label="Ghent, Belgium", tier=4, parents=("Belgium",),
           tags=frozenset({"city", "low-frequency", "north"})),
    Region(label="Liege, Belgium", tier=4, parents=("Belgium",),
           tags=frozenset({"city", "low-frequency", "north"})),

    # ── North America ────────────────────────────────────────────────────────

    # United States
    Region(label="United States", tier=2, parents=("North America",),
           tags=frozenset({"country", "high-frequency", "north"})),
    Region(label="New York, United States", tier=4, parents=("United States",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Los Angeles, United States", tier=4, parents=("United States",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Washington DC, United States", tier=4, parents=("United States",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="Chicago, United States", tier=4, parents=("United States",),
           tags=frozenset({"city", "high-frequency", "north"})),
    Region(label="San Francisco, United States", tier=4, parents=("United States",),
           tags=frozenset({"city", "high-frequency", "north"})),

]


# ---------------------------------------------------------------------------
# Index helpers
# ---------------------------------------------------------------------------

_BY_LABEL: dict[str, Region] = {r.label: r for r in REGIONS}
_BY_TIER: dict[int, list[Region]] = {}
for _r in REGIONS:
    _BY_TIER.setdefault(_r.tier, []).append(_r)


def get(label: str) -> Region:
    return _BY_LABEL[label]


def by_tier(tier: int) -> list[Region]:
    return list(_BY_TIER.get(tier, []))


def by_tag(tag: str) -> list[Region]:
    return [r for r in REGIONS if tag in r.tags]


def sub_regions(country_label: str, tier: int | None = None) -> list[Region]:
    results = [r for r in REGIONS if country_label in r.parents]
    if tier is not None:
        results = [r for r in results if r.tier == tier]
    return results
