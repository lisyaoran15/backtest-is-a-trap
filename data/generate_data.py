import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

np.random.seed(42)

# ── Constants ─────────────────────────────────────────────────
MONTHLY_VOLUME = 1000
LOAN_TERMS     = [3, 6, 12, 24]
TERM_WEIGHTS   = [0.10, 0.25, 0.40, 0.25]

INTEREST_RATES = {
    3 : {'1': 0.12, '2': 0.14, '3': 0.16, '4': 0.18, '5': None},
    6 : {'1': 0.13, '2': 0.15, '3': 0.17, '4': 0.19, '5': None},
    12: {'1': 0.14, '2': 0.16, '3': 0.18, '4': 0.20, '5': None},
    24: {'1': 0.16, '2': 0.18, '3': 0.21, '4': 0.24, '5': None},
}

# Monthly probability of first delinquency (current → 30dpd)
# Risk multiplier sẽ scale theo CIC group và PTI
BASE_DELINQUENCY_RATE = {
    1 : 0.028, 2 : 0.030, 3 : 0.032, 4 : 0.032,
    5 : 0.030, 6 : 0.028, 7 : 0.026, 8 : 0.024,
    9 : 0.022, 10: 0.020, 11: 0.018, 12: 0.016,
}

# Transition matrix (per month)
TRANSITIONS = {
    'current': {
        '30dpd' : None,  # = BASE_DELINQUENCY_RATE * risk_mult
        'current': None, # = 1 - above
    },
    '30dpd': {
        'current': 0.40, # cure rate
        '60dpd'  : 0.60, # roll rate
    },
    '60dpd': {
        'current': 0.20, # cure rate
        '90dpd'  : 0.80, # roll rate
    },
    '90dpd': {
        'current': 0.10, # cure rate
        'default': 0.90, # roll to default
    },
}

def pmt(principal, annual_rate, n_months):
    if annual_rate == 0:
        return principal / n_months
    r = annual_rate / 12
    return principal * r * (1 + r)**n_months / ((1 + r)**n_months - 1)


def generate_applications(start_date, end_date, id_start=0):
    records    = []
    customer_id = id_start
    current    = start_date

    while current <= end_date:
        n = np.random.poisson(MONTHLY_VOLUME)

        for _ in range(n):
            # ── Demographics ──────────────────────────────────
            age            = int(np.clip(np.random.normal(35, 9), 21, 65))
            gender         = np.random.choice(['M', 'F'], p=[0.58, 0.42])
            province       = np.random.choice(
                ['HN', 'HCM', 'DN', 'HP', 'CT', 'BD', 'OTHER'],
                p=[0.22, 0.28, 0.10, 0.07, 0.06, 0.05, 0.22])
            marital_status = np.random.choice(
                ['single', 'married', 'divorced', 'widowed'],
                p=[0.35, 0.55, 0.07, 0.03])
            education      = np.random.choice(
                ['primary', 'secondary', 'college', 'university', 'postgrad'],
                p=[0.05, 0.20, 0.25, 0.42, 0.08])
            n_dependents   = np.random.choice([0,1,2,3,4], p=[0.25,0.20,0.35,0.15,0.05])
            housing_status = np.random.choice(
                ['owned', 'rented', 'family', 'mortgaged'],
                p=[0.35, 0.30, 0.25, 0.10])

            # ── Employment & Income ───────────────────────────
            employment_type = np.random.choice(
                ['salaried','self_employed','business_owner','government','retired'],
                p=[0.45, 0.20, 0.15, 0.15, 0.05])
            job_seniority_months = int(np.clip(np.random.exponential(36), 1, 360))

            income_map = {
                'salaried'      : (16.2, 0.5, 5e6, 80e6),
                'government'    : (16.0, 0.4, 5e6, 50e6),
                'business_owner': (16.8, 0.6, 10e6, 200e6),
                'self_employed' : (16.0, 0.7, 4e6, 100e6),
                'retired'       : (15.5, 0.4, 3e6, 30e6),
            }
            mu, sigma, lo, hi = income_map[employment_type]
            monthly_income = np.clip(np.random.lognormal(mu, sigma), lo, hi)

            income_source = np.random.choice(
                ['salary_transfer', 'cash', 'business_account'],
                p=[0.60, 0.25, 0.15])

            # ── Loan Application ──────────────────────────────
            loan_purpose = np.random.choice(
                ['home_renovation','consumer_purchase','travel','education',
                 'medical','wedding','debt_consolidation','other'],
                p=[0.20,0.20,0.08,0.10,0.10,0.08,0.15,0.09])

            loan_amount  = round(np.clip(np.random.lognormal(17.5, 0.7), 10e6, 300e6), -6)
            loan_term    = np.random.choice(LOAN_TERMS, p=TERM_WEIGHTS)

            # ── CIC Data ──────────────────────────────────────
            cic_worst_group = np.random.choice(
                ['1','2','3','4','5'],
                p=[0.55, 0.25, 0.12, 0.06, 0.02])

            if cic_worst_group == '5' and np.random.random() > 0.05:
                continue

            n_institutions     = np.random.poisson(1.5)
            n_institutions     = min(n_institutions, 8)
            total_outstanding  = np.clip(np.random.lognormal(17.0, 1.0), 0, 2e9) if n_institutions > 0 else 0
            overdue_amount     = 0
            n_overdue          = 0

            if cic_worst_group in ['3','4','5']:
                overdue_amount = total_outstanding * np.random.uniform(0.05, 0.4)
                n_overdue      = np.random.randint(1, 8)
            elif cic_worst_group == '2':
                overdue_amount = total_outstanding * np.random.uniform(0, 0.05)
                n_overdue      = np.random.randint(0, 2)

            n_new_loans_6m   = min(np.random.poisson(0.5), 5)
            n_enquiries_6m   = min(np.random.poisson(1.2), 10)
            n_loans_total    = n_institutions + np.random.randint(0, 5)
            has_cc_other     = int(np.random.binomial(1, 0.35))
            cc_avg_balance   = np.clip(np.random.lognormal(16.0, 0.8), 0, 200e6) if has_cc_other else 0
            total_debt_to_income  = total_outstanding / (monthly_income * 12) if monthly_income > 0 else 0
            loan_to_total_debt    = loan_amount / (total_outstanding + loan_amount) if total_outstanding > 0 else 1.0
            loan_to_income        = loan_amount / (monthly_income * 12)

            # ── Interest rate & PMT ───────────────────────────
            annual_rate = INTEREST_RATES[loan_term].get(cic_worst_group)
            if annual_rate is None:
                continue

            monthly_payment   = round(pmt(loan_amount, annual_rate, loan_term), 0)
            payment_to_income = monthly_payment / monthly_income

            if payment_to_income > 0.60:
                continue

            day           = np.random.randint(1, 29)
            approval_date = current.replace(day=day)

            records.append({
                'customer_id'              : f"LN{str(customer_id).zfill(7)}",
                'approval_date'            : approval_date.date(),
                'age'                      : age,
                'gender'                   : gender,
                'province'                 : province,
                'marital_status'           : marital_status,
                'education'                : education,
                'n_dependents'             : n_dependents,
                'housing_status'           : housing_status,
                'employment_type'          : employment_type,
                'job_seniority_months'     : job_seniority_months,
                'monthly_income'           : round(monthly_income, 0),
                'income_source'            : income_source,
                'loan_purpose'             : loan_purpose,
                'loan_amount'              : loan_amount,
                'loan_term_months'         : loan_term,
                'annual_interest_rate'     : annual_rate,
                'monthly_payment'          : monthly_payment,
                'loan_to_income_ratio'     : round(loan_to_income, 4),
                'payment_to_income'        : round(payment_to_income, 4),
                'cic_worst_group_12m'      : cic_worst_group,
                'cic_n_institutions'       : n_institutions,
                'cic_total_outstanding'    : round(total_outstanding, 0),
                'cic_overdue_amount_12m'   : round(overdue_amount, 0),
                'cic_n_overdue_12m'        : n_overdue,
                'cic_n_new_loans_6m'       : n_new_loans_6m,
                'cic_n_enquiries_6m'       : n_enquiries_6m,
                'cic_n_loans_total'        : n_loans_total,
                'cic_has_cc_other'         : has_cc_other,
                'cic_cc_avg_balance_12m'   : round(cc_avg_balance, 0),
                'cic_total_debt_to_income' : round(total_debt_to_income, 4),
                'cic_loan_to_total_debt'   : round(loan_to_total_debt, 4),
            })
            customer_id += 1

        current += relativedelta(months=1)

    return pd.DataFrame(records)


def generate_performance(applications):
    records = []

    for _, row in applications.iterrows():
        cid           = row['customer_id']
        approval_date = pd.to_datetime(row['approval_date'])
        loan_term     = row['loan_term_months']
        cic_group     = row['cic_worst_group_12m']
        pti           = row['payment_to_income']

        track_months = min(loan_term, 12)

        # Risk multiplier
        risk_mult = {'1': 0.6, '2': 0.9, '3': 1.4, '4': 2.2, '5': 3.5}.get(cic_group, 1.0)
        if pti > 0.4:
            risk_mult *= 1.4
        elif pti < 0.2:
            risk_mult *= 0.7

        status = 'current'
        dpd    = 0

        for mob in range(1, track_months + 1):
            performance_date = approval_date + relativedelta(months=mob)

            # Giữ nguyên default
            if status == 'default':
                records.append({
                    'customer_id'     : cid,
                    'performance_date': performance_date.date(),
                    'mob'             : mob,
                    'status'          : 'default',
                    'dpd'             : dpd,
                })
                continue

            # Prepaid
            prepaid_prob = 0.004 * mob * max(0.1, 1 - pti * 2)
            if status == 'current' and np.random.random() < prepaid_prob:
                records.append({
                    'customer_id'     : cid,
                    'performance_date': performance_date.date(),
                    'mob'             : mob,
                    'status'          : 'prepaid',
                    'dpd'             : 0,
                })
                break

            # Transition
            if status == 'current':
                delinq_rate = BASE_DELINQUENCY_RATE.get(mob, 0.010) * risk_mult
                delinq_rate = min(delinq_rate, 0.15)  # cap at 15%
                if np.random.random() < delinq_rate:
                    status = '30dpd'
                    dpd    = np.random.randint(1, 31)

            elif status == '30dpd':
                r = np.random.random()
                if r < 0.40:
                    status = 'current'
                    dpd    = 0
                else:
                    status = '60dpd'
                    dpd    = np.random.randint(31, 61)

            elif status == '60dpd':
                r = np.random.random()
                if r < 0.20:
                    status = 'current'
                    dpd    = 0
                else:
                    status = '90dpd'
                    dpd    = np.random.randint(61, 91)

            elif status == '90dpd':
                r = np.random.random()
                if r < 0.10:
                    status = 'current'
                    dpd    = 0
                else:
                    status = 'default'
                    dpd    = np.random.randint(91, 180)

            if mob == track_months and status not in ['default', 'prepaid']:
                status = 'closed'
                dpd    = 0

            records.append({
                'customer_id'     : cid,
                'performance_date': performance_date.date(),
                'mob'             : mob,
                'status'          : status,
                'dpd'             : dpd,
            })

    return pd.DataFrame(records)


def print_summary(name, apps, perf):
    defaulted = apps[apps['customer_id'].isin(
        perf[perf['status']=='default']['customer_id'].unique()
    )]
    print(f"  {name}")
    print(f"    Applications : {len(apps):,}")
    print(f"    Performance  : {len(perf):,} rows")
    print(f"    Default rate : {len(defaulted)/len(apps):.2%}")
    print(f"    Status dist  :")
    for s, c in perf['status'].value_counts().items():
        print(f"      {s:<10}: {c:,} ({c/len(perf):.1%})")


if __name__ == "__main__":
    import os
    os.makedirs('/tmp/loan_data', exist_ok=True)

    # Dataset 1: Train/Test
    print("=" * 55)
    print("DATASET 1 — Train/Test (1/2019 - 12/2024)")
    print("=" * 55)
    train_apps = generate_applications(datetime(2019,1,1), datetime(2024,12,31), id_start=0)
    train_apps.to_csv('D:/backtest-is-a-trap/data/application_train.csv', index=False)
    train_perf = generate_performance(train_apps)
    train_perf.to_csv('D:/backtest-is-a-trap/data/performance_train.csv', index=False)
    print_summary("Train", train_apps, train_perf)

    # Dataset 2: OOT
    print("\n" + "=" * 55)
    print("DATASET 2 — OOT (1/2025 - 12/2025)")
    print("=" * 55)
    oot_apps = generate_applications(datetime(2025,1,1), datetime(2025,12,31), id_start=100000)
    oot_apps.to_csv('D:/backtest-is-a-trap/data/application_oot.csv', index=False)
    oot_perf = generate_performance(oot_apps)
    oot_perf.to_csv('D:/backtest-is-a-trap/data/performance_oot.csv', index=False)
    print_summary("OOT", oot_apps, oot_perf)

    print("\nDone.")
