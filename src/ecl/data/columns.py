"""Diccionario de columnas de Lending Club clasificado por momento de observación.

La clasificación existe para evitar *leakage*: un modelo de PD de originación
solo puede usar información disponible el día en que se otorgó el préstamo.
Todo lo que se observa después (pagos, recuperos, FICO actualizado, planes de
hardship) sirve para construir el target, la LGD, la EAD o el staging, pero
nunca como variable explicativa de la PD de originación.

Roles:

- ``ORIGINACION``: conocidas al otorgar el préstamo. Insumo de la PD de
  originación y del scorecard.
- ``COMPORTAMIENTO``: observadas en la fecha de reporte (snapshot del dataset).
  Insumo del staging (SICR) y de la PD a la fecha de reporte.
- ``RESULTADO``: flujos y estados posteriores. Insumo del target de default,
  de la LGD y de la EAD. Nunca entran como features.
- ``DESCARTADAS``: identificadores, texto libre o variables sin uso previsto.

Fuente de los nombres: diccionario oficial de Lending Club (LCDataDictionary).
Algunos nombres difieren entre el diccionario y el CSV de Kaggle; el chequeo de
esquema de ``build_parquet`` informa las diferencias en lugar de fallar.
"""

from __future__ import annotations

ORIGINACION: list[str] = [
    # Préstamo
    "loan_amnt",
    "funded_amnt",
    "term",
    "int_rate",
    "installment",
    "grade",
    "sub_grade",
    "purpose",
    "issue_d",
    "initial_list_status",
    "application_type",
    "disbursement_method",
    "policy_code",
    # Deudor
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "dti",
    "addr_state",
    "zip_code",
    # Co-deudor (solicitudes conjuntas)
    "annual_inc_joint",
    "dti_joint",
    "verification_status_joint",
    "revol_bal_joint",
    "sec_app_fico_range_low",
    "sec_app_fico_range_high",
    "sec_app_earliest_cr_line",
    "sec_app_inq_last_6mths",
    "sec_app_mort_acc",
    "sec_app_open_acc",
    "sec_app_revol_util",
    "sec_app_open_act_il",
    "sec_app_num_rev_accts",
    "sec_app_chargeoff_within_12_mths",
    "sec_app_collections_12_mths_ex_med",
    "sec_app_mths_since_last_major_derog",
    # Bureau al momento de la solicitud
    "fico_range_low",
    "fico_range_high",
    "earliest_cr_line",
    "delinq_2yrs",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "mths_since_last_major_derog",
    "open_acc",
    "pub_rec",
    "pub_rec_bankruptcies",
    "revol_bal",
    "revol_util",
    "total_acc",
    "collections_12_mths_ex_med",
    "acc_now_delinq",
    "tot_coll_amt",
    "tot_cur_bal",
    "total_rev_hi_lim",
    "open_acc_6m",
    "open_act_il",
    "open_il_12m",
    "open_il_24m",
    "mths_since_rcnt_il",
    "total_bal_il",
    "il_util",
    "open_rv_12m",
    "open_rv_24m",
    "max_bal_bc",
    "all_util",
    "inq_fi",
    "total_cu_tl",
    "inq_last_12m",
    "acc_open_past_24mths",
    "avg_cur_bal",
    "bc_open_to_buy",
    "bc_util",
    "chargeoff_within_12_mths",
    "delinq_amnt",
    "mo_sin_old_il_acct",
    "mo_sin_old_rev_tl_op",
    "mo_sin_rcnt_rev_tl_op",
    "mo_sin_rcnt_tl",
    "mort_acc",
    "mths_since_recent_bc",
    "mths_since_recent_bc_dlq",
    "mths_since_recent_inq",
    "mths_since_recent_revol_delinq",
    "num_accts_ever_120_pd",
    "num_actv_bc_tl",
    "num_actv_rev_tl",
    "num_bc_sats",
    "num_bc_tl",
    "num_il_tl",
    "num_op_rev_tl",
    "num_rev_accts",
    "num_rev_tl_bal_gt_0",
    "num_sats",
    "num_tl_120dpd_2m",
    "num_tl_30dpd",
    "num_tl_90g_dpd_24m",
    "num_tl_op_past_12m",
    "pct_tl_nvr_dlq",
    "percent_bc_gt_75",
    "tax_liens",
    "tot_hi_cred_lim",
    "total_bal_ex_mort",
    "total_bc_limit",
    "total_il_high_credit_limit",
]

COMPORTAMIENTO: list[str] = [
    # Estado a la fecha de reporte: define Stage 3 y el backstop de 30 días.
    "loan_status",
    "out_prncp",
    "next_pymnt_d",
    "last_credit_pull_d",
    # FICO actualizado: variable de comportamiento para el SICR cuantitativo.
    "last_fico_range_low",
    "last_fico_range_high",
    # Hardship y planes de pago: indicadores cualitativos de SICR (forbearance).
    "pymnt_plan",
    "hardship_flag",
    "hardship_type",
    "hardship_reason",
    "hardship_status",
    "hardship_start_date",
    "hardship_end_date",
    "hardship_length",
    "hardship_dpd",
    "hardship_loan_status",
]

RESULTADO: list[str] = [
    # Pagos acumulados: EAD al default y fecha de default estimada.
    "total_pymnt",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    # Recuperos post charge-off: LGD realizada.
    "recoveries",
    "collection_recovery_fee",
    # Acuerdos de cancelación: afectan la LGD.
    "debt_settlement_flag",
    "debt_settlement_flag_date",
    "settlement_status",
    "settlement_date",
    "settlement_amount",
    "settlement_percentage",
    "settlement_term",
]

DESCARTADAS: list[str] = [
    "id",  # se conserva como clave aparte, ver CLAVE
    "member_id",
    "url",
    "desc",
    "title",
    "emp_title",
    "funded_amnt_inv",
    "out_prncp_inv",
    "total_pymnt_inv",
    "deferral_term",
    "hardship_amount",
    "payment_plan_start_date",
    "orig_projected_additional_accrued_interest",
    "hardship_payoff_balance_amount",
    "hardship_last_payment_amount",
]

CLAVE = "id"

# Columnas con formato de fecha "Mon-YYYY" (por ejemplo "Dec-2015").
FECHAS: list[str] = [
    "issue_d",
    "earliest_cr_line",
    "sec_app_earliest_cr_line",
    "last_pymnt_d",
    "next_pymnt_d",
    "last_credit_pull_d",
    "hardship_start_date",
    "hardship_end_date",
    "debt_settlement_flag_date",
    "settlement_date",
]

# Columnas de texto categórico: se dejan como VARCHAR.
CATEGORICAS: list[str] = [
    "grade",
    "sub_grade",
    "purpose",
    "initial_list_status",
    "application_type",
    "disbursement_method",
    "home_ownership",
    "verification_status",
    "verification_status_joint",
    "addr_state",
    "zip_code",
    "loan_status",
    "pymnt_plan",
    "hardship_flag",
    "hardship_type",
    "hardship_reason",
    "hardship_status",
    "hardship_loan_status",
    "debt_settlement_flag",
    "settlement_status",
]

# Columnas con parseo especial (texto a número).
ESPECIALES: list[str] = ["term", "emp_length", "int_rate", "revol_util"]

ROLES: dict[str, list[str]] = {
    "originacion": ORIGINACION,
    "comportamiento": COMPORTAMIENTO,
    "resultado": RESULTADO,
}


def columnas_a_cargar() -> list[str]:
    """Clave más todas las columnas con rol asignado, sin duplicados y en orden."""
    vistas: dict[str, None] = {CLAVE: None}
    for cols in ROLES.values():
        for c in cols:
            vistas.setdefault(c, None)
    return list(vistas)


def rol_de(columna: str) -> str:
    """Devuelve el rol de una columna o ``"descartada"`` si no tiene uno."""
    if columna == CLAVE:
        return "clave"
    for rol, cols in ROLES.items():
        if columna in cols:
            return rol
    return "descartada"


def _chequear_consistencia() -> None:
    todas = ORIGINACION + COMPORTAMIENTO + RESULTADO
    duplicadas = {c for c in todas if todas.count(c) > 1}
    if duplicadas:
        raise ValueError(f"Columnas con más de un rol: {sorted(duplicadas)}")
    cargadas = set(columnas_a_cargar())
    for nombre, grupo in (("FECHAS", FECHAS), ("CATEGORICAS", CATEGORICAS), ("ESPECIALES", ESPECIALES)):
        sobrantes = set(grupo) - cargadas
        if sobrantes:
            raise ValueError(f"{nombre} tiene columnas que no se cargan: {sorted(sobrantes)}")


_chequear_consistencia()
