"""Contrat d'entrée et de sortie de l'API, avec les règles de validation métier."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DemandeCredit(BaseModel):
    """Demande de crédit. Les 766 variables du modèle sont calculées à partir de ces champs et de l'historique."""

    # strict : "35" (texte) est refusé là où un nombre est attendu
    model_config = ConfigDict(
        strict=True,
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "examples": [
                {
                    "genre": "F",
                    "age": 42,
                    "anciennete_emploi": 8.5,
                    "revenu_annuel": 180000,
                    "montant_credit": 450000,
                    "annuite": 24000,
                    "prix_bien": 400000,
                    "nb_enfants": 1,
                    "nb_personnes_foyer": 3,
                    "niveau_etudes": "superieur",
                    "score_externe_2": 0.62,
                    "score_externe_3": 0.55,
                }
            ]
        },
    )

    client_id: int | None = Field(
        None, ge=1, le=10**12, description="Client connu : son historique complète la demande"
    )
    genre: Literal["F", "M"]
    age: float = Field(ge=18, le=100, description="Âge en années")
    anciennete_emploi: float | None = Field(ge=0, le=70, description="En années ; null si sans emploi ou retraité")
    revenu_annuel: float = Field(gt=0, le=1e9)
    montant_credit: float = Field(gt=0, le=1e9)
    annuite: float = Field(gt=0, le=1e9, description="Montant remboursé chaque année")
    prix_bien: float = Field(gt=0, le=1e9)
    nb_enfants: int = Field(ge=0, le=20)
    nb_personnes_foyer: int = Field(ge=1, le=30)
    niveau_etudes: Literal["secondaire_inferieur", "secondaire", "superieur_incomplet", "superieur", "doctorat"]
    type_contrat: Literal["classique", "renouvelable"] = "classique"
    score_externe_1: float | None = Field(None, ge=0, le=1)
    score_externe_2: float | None = Field(None, ge=0, le=1)
    score_externe_3: float | None = Field(None, ge=0, le=1)

    @model_validator(mode="after")
    def _coherence(self):
        if self.anciennete_emploi is not None and self.anciennete_emploi > self.age - 14:
            raise ValueError("anciennete_emploi est incompatible avec l'âge")
        if self.annuite >= self.montant_credit:
            raise ValueError("annuite doit être inférieure à montant_credit")
        if self.nb_personnes_foyer <= self.nb_enfants:
            raise ValueError("nb_personnes_foyer doit compter au moins un adulte en plus des enfants")
        return self


class Prediction(BaseModel):
    request_id: str
    client_id: int | None
    probabilite_defaut: float = Field(description="Entre 0 et 1 : plus elle est élevée, plus le risque est grand")
    decision: Literal["accordé", "refusé"]
    seuil: float
    historique_utilise: bool
    version_modele: str


class Sante(BaseModel):
    statut: Literal["ok"]
    commit: str  # version du code en service
    version_modele: str
    base_de_donnees: Literal["ok", "indisponible", "non configurée"]
