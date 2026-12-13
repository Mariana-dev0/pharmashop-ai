from pathlib import Path

import pandas as pd


def _normalize_yes_no(series: pd.Series) -> pd.Series:
    """Normalize values such as 'sí', 'si', 'no' so they can be compared."""
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .str.normalize("NFKD")
        .str.encode("ascii", errors="ignore")
        .str.decode("ascii")
    )


def generate_schedule(
    cycles: pd.DataFrame,
    customers: pd.DataFrame,
    catalog: pd.DataFrame,
    contacts: pd.DataFrame,
    start_date: str,
    end_date: str,
    days_before: int = 2,
    days_after: int = 5,
    max_contacts: int = 3,
    period_days: int = 30,
) -> pd.DataFrame:
    """
    Generate a deterministic contact schedule.

    Returns one row per customer and contact date.
    The products of the same customer that are due on that day
    are grouped into a single row.
    """

    output_columns = [
        "fecha",
        "cliente_id",
        "skus",
        "cantidad_productos",
        "motivo",
    ]

    if cycles.empty:
        return pd.DataFrame(columns=output_columns)

    # Copies so the DataFrames we received are not modified.
    cycles = cycles.copy()
    customers = customers.copy()
    catalog = catalog.copy()
    contacts = contacts.copy()

    # Convert the dates to datetime so they can be compared correctly.
    cycles["proxima_compra_estimada"] = pd.to_datetime(
        cycles["proxima_compra_estimada"]
    )
    contacts["fecha"] = pd.to_datetime(contacts["fecha"])

    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()

    if start > end:
        raise ValueError("fecha_inicio no puede ser posterior a fecha_fin.")

    # Normalize the consent values.
    customers["acepta_contacto_normalizado"] = _normalize_yes_no(
        customers["acepta_contacto"]
    )

    eligible_customers = customers[
        customers["acepta_contacto_normalizado"].isin(["si", "sí"])
    ].copy()

    # Exclude prescription products.
    # Other products, including over-the-counter medicines,
    # can appear in the schedule if they meet the other conditions.
    catalog["bajo_receta_normalizado"] = _normalize_yes_no(
        catalog["bajo_receta"]
    )

    non_prescription_skus = set(
        catalog.loc[
            ~catalog["bajo_receta_normalizado"].isin(["si", "sí"]),
            "sku",
        ].astype(str)
    )

    allowed_customers = set(
        eligible_customers["cliente_id"].astype(str)
    )

    cycles["cliente_id"] = cycles["cliente_id"].astype(str)
    cycles["sku"] = cycles["sku"].astype(str)

    # Keep only cycles of customers who accepted contact
    # and products that do not require a prescription.
    cycles = cycles[
        cycles["cliente_id"].isin(allowed_customers)
        & cycles["sku"].isin(non_prescription_skus)
    ].copy()

    if cycles.empty:
        return pd.DataFrame(columns=output_columns)

    # Each product has its own contact window.
    cycles["inicio_ventana"] = (
        cycles["proxima_compra_estimada"]
        - pd.to_timedelta(days_before, unit="D")
    )
    cycles["fin_ventana"] = (
        cycles["proxima_compra_estimada"]
        + pd.to_timedelta(days_after, unit="D")
    )

    # Prepare the contact history per customer.
    contacts["cliente_id"] = contacts["cliente_id"].astype(str)

    history = {
        customer_id: list(group["fecha"].dt.normalize())
        for customer_id, group in contacts.groupby("cliente_id")
    }

    # Customer-product pairs already included in this schedule.
    # Since contactos.csv has no SKU, we cannot know whether a past
    # contact corresponded to a specific product.
    contacted_pairs = set()

    # Avoid scheduling a second contact on the same day if one is
    # already recorded for that customer in contactos.csv.
    customers_contacted_by_date = set(
        zip(
            contacts["cliente_id"],
            contacts["fecha"].dt.normalize(),
        )
    )

    schedule_rows = []

    for date in pd.date_range(start, end, freq="D"):
        # Find the products whose window includes this day.
        candidates = cycles[
            (cycles["inicio_ventana"] <= date)
            & (cycles["fin_ventana"] >= date)
        ]

        # Remove pairs already contacted in this cycle.
        candidates = candidates[
            ~candidates.apply(
                lambda row: (
                    row["cliente_id"],
                    row["sku"],
                ) in contacted_pairs,
                axis=1,
            )
        ]

        if candidates.empty:
            continue


        # A customer may have several eligible products on the same day.
        for customer_id, group in candidates.groupby("cliente_id"):
            if (customer_id, date) in customers_contacted_by_date:
                continue

            # Count historical contacts and those already scheduled
            # in the previous 30 days, including the lower bound.
            lower_bound = date - pd.Timedelta(days=period_days)

            previous_dates = [
                contact_date
                for contact_date in history.get(customer_id, [])
                if lower_bound <= contact_date < date
            ]

            if len(previous_dates) >= max_contacts:
                # We do not mark the products as contacted:
                # they can be evaluated again the next day.



                continue

            skus = sorted(group["sku"].unique())

            schedule_rows.append(
                {
                    "fecha": date,
                    "cliente_id": customer_id,
                    "skus": ";".join(skus),
                    "cantidad_productos": len(skus),
                    "motivo": "reposicion",
                }
            )

            # Record that these products already had their contact
            # for this cycle.
            for sku in skus:
                contacted_pairs.add((customer_id, sku))

            # The new contact counts toward the limit for the following days.
            history.setdefault(customer_id, []).append(date)
            customers_contacted_by_date.add((customer_id, date))

    result = pd.DataFrame(
        schedule_rows,
        columns=output_columns,
    )

    if not result.empty:
        result = result.sort_values(
            ["fecha", "cliente_id"]
        ).reset_index(drop=True)

    return result
