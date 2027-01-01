"""Validated definitions for custom RCA evidence types."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Position(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    name: str = Field(min_length=1, max_length=120)
    start: int = Field(ge=1)
    end: int = Field(ge=1)


class EvidenceParsingOptions(BaseModel):
    """A draft can be tested before its descriptive fields are written."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True,
    )

    file_format: Literal[
        "pdf", "json", "jsonl", "csv", "txt", "log",
        "pos", "docx", "parquet", "yaml", "xml", "ini",
    ]

    positions: list[Position] = Field(
        default_factory=list,
        max_length=256,
    )

    @model_validator(mode="after")
    def check_positions(self):
        if self.file_format == "pos" and not self.positions:
            raise ValueError(
                "Define at least one fixed-width field for POS."
            )

        if self.file_format != "pos" and self.positions:
            raise ValueError(
                "Only POS supports fixed-width fields."
            )

        names = set()
        previous_end = 0

        for field in self.positions:
            if field.name.casefold() in names:
                raise ValueError(
                    f"Duplicate field name '{field.name}'."
                )

            if field.start <= previous_end or field.end < field.start:
                raise ValueError(
                    f"Check the column order and range for '{field.name}'."
                )

            names.add(field.name.casefold())
            previous_end = field.end

        return self


class EvidenceTypeDefinition(EvidenceParsingOptions):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=2000)
    interpretation: str = Field(min_length=1, max_length=4000)
    rca_instructions: str = Field(min_length=1, max_length=4000)
