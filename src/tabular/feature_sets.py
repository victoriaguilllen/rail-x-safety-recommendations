"""Clasificación de las columnas de FRA Form 54 según cuándo se conocen.

- TARGET: la causa (de ella sale la familia T/H/S/E/M).
- IDENTIFIERS: claves, números y texto libre de alta cardinalidad; no se usan como features.
- PRE_ACCIDENT: condiciones conocidas antes o en el instante del accidente -> modelo "honesto".
- POST_ACCIDENT: consecuencias o resultados de la investigación -> fuga de información.
- DOUBTFUL: casos discutibles; se dejan fuera del modelo honesto y se documentan.

Evidencia empírica de fuga (registros desde 2000, ver docs/fra_variables.md):
- Causing Car Initials: relleno en el 81 % de la familia E frente a ~1 % en el resto.
- Grade Crossing ID: relleno en el 37 % de la familia M frente a ~0 % en el resto.
- Accident Type: el 94 % de la familia T son descarrilamientos; "Hwy-rail crossing" solo en M.
- Track Damage Cost: mediana 9.500 $ en T frente a 100 $ en H.
"""

TARGET = ["Primary Accident Cause Code", "Primary Accident Cause", "Contributing Accident Cause Code",
          "Contributing Accident Cause", "Accident Cause Code", "Accident Cause"]

IDENTIFIERS = [
    "Reporting Railroad Name", "Accident Number", "PDF Link", "Other Accident Number",
    "Other Accident Year", "Other Accident Month", "Maintenance Accident Number", "Maintenance Accident Year",
    "Maintenance Accident Month", "Train Number", "First Car Number", "Causing Car Number", "Incident Key",
    "Report Key", "Station", "Milepost", "Subdivision", "Division", "Division Code", "Track Name",
    "County Code", "County Name", "State Name", "State Abbreviation", "Latitude", "Longitude", "Location",
    "Reporting Railroad Holding Company", "Reporting Parent Railroad Name", "Joint CD", "Year",
]

PRE_ACCIDENT = {
    "numeric": [
        "Accident Year", "Accident Month", "Day", "Temperature", "Track Density", "Train Speed",
        "Maximum Speed", "Gross Tonnage", "Hazmat Cars", "Head End Locomotives",
        "Mid Train Manual Locomotives", "Mid Train Remote Locomotives", "Rear End Manual Locomotives",
        "Rear End Remote Locomotives", "Loaded Freight Cars", "Loaded Passenger Cars", "Empty Freight Cars",
        "Empty Passenger Cars", "Cabooses", "Engineers On Duty", "Firemen On Duty", "Conductors On Duty",
        "Brakemen On Duty", "Hours Engineers On Duty", "Minutes Engineers On Duty",
        "Hours Conductors On Duty", "Minutes Conductors On Duty",
    ],
    "categorical": [
        "Time", "Visibility", "Weather Condition", "Track Type", "Track Class", "Train Direction",
        "Equipment Type", "Equipment Attended", "Recorded Estimated Speed", "Signalization",
        "Method of Operation", "Remote Control Locomotive", "Passengers Transported", "State Code", "District",
        "Reporting Railroad Code", "Reporting Railroad Class", "Reporting Railroad Passenger",
        "Reporting Railroad Commuter", "Reporting Railroad Switching Terminal", "Reporting Railroad Tourist",
        "Reporting Railroad Freight", "Reporting Railroad Short Line",
    ],
}

POST_ACCIDENT = [
    # Tipo y desarrollo del accidente
    "Accident Type Code", "Accident Type", "Grade Crossing ID",
    # Vehículos implicados / descarrilados (identifican el vehículo causante)
    "First Car Initials", "First Car Position", "First Car Loaded", "Causing Car Initials",
    "Causing Car Position", "Causing Car Loaded", "Derailed Head End Locomotives",
    "Derailed Mid Train Manual Locomotives", "Derailed Mid Train Remote Locomotives",
    "Derailed Rear End Manual Locomotives", "Derailed Rear End Remote Locomotives",
    "Derailed Loaded Freight Cars", "Derailed Loaded Passenger Cars", "Derailed Empty Freight Cars",
    "Derailed Empty Passenger Cars", "Derailed Cabooses",
    # Consecuencias
    "Hazmat Cars Damaged", "Hazmat Released Cars", "Persons Evacuated", "Equipment Damage Cost",
    "Track Damage Cost", "Total Damage Cost", "Railroad Employees Killed", "Railroad Employees Injured",
    "Passengers Killed", "Passengers Injured", "Others Killed", "Others Injured",
    "Reporting Railroad Fatalities for 55a", "Reporting Railroad Injuries for 55a", "Total Persons Killed",
    "Total Persons Injured", "Total Killed Form 54", "Total Injured Form 54",
    # Pruebas posteriores al accidente
    "Positive Alcohol Tests", "Positive Drug Tests",
    # Texto libre redactado tras el accidente (enuncia la causa)
    "Narrative",
]

DOUBTFUL = [
    # Códigos suplementarios del Apéndice J de la guía FRA: describen circunstancias operativas,
    # pero algunos podrían registrarse a raíz de la investigación
    "Adjunct Code 1", "Adjunct Name 1", "Adjunct Code 2", "Adjunct Name 2", "Adjunct Code 3", "Adjunct Name 3",
    # Bloques de estudios especiales: contenido variable según la campaña
    "Special Study 1", "Special Study 2",
    # Otro ferrocarril implicado: más frecuente en colisiones (resultado del accidente)
    "Other Railroad Code", "Other Railroad Name",
    # Relleno en el 100 % de los registros: no aporta información
    "Maintenance Railroad Code", "Maintenance Railroad Name",
    # Duplicados de otras columnas
    "Visibility Code", "Weather Condition Code", "Track Type Code", "Train Direction Code",
    "Equipment Type Code", "Signalization Code", "Method of Operation Code", "Remote Control Locomotive Code",
    "Date", "Joint Track Type", "Joint Track Class", "Class Code", "Class", "Reporting Railroad SMT Grouping",
    "Reporting Parent Railroad Code", "Reporting Railroad Individual Class",
]

CAUSE_FAMILIES = {
    "T": "Vía / infraestructura",
    "H": "Factor humano",
    "S": "Señalización / control de tren",
    "E": "Material rodante",
    "M": "Otros / externos",
}


def pre_accident_features() -> list[str]:
    return PRE_ACCIDENT["numeric"] + PRE_ACCIDENT["categorical"]


def all_features_with_leakage() -> list[str]:
    """Para el experimento "antes": todo menos objetivo e identificadores."""
    return pre_accident_features() + [c for c in POST_ACCIDENT if c != "Narrative"]
