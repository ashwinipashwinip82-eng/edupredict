"""Database Initialization and Administrator Account Seeder Script.

Run this script to initialize the SQLite database tables and seed
the default administrator account:
    python seed_db.py
"""

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.append(str(BASE_DIR))

from app.database import (
    init_db,
    get_all_admins,
    get_all_registered_students,
    get_admin_dashboard_metrics,
    create_admin_account
)

if __name__ == "__main__":
    print("=" * 70)
    print("PEDAGOGY AI - DATABASE INITIALIZATION & SEEDER")
    print("=" * 70)

    # 1. Initialize Tables & Seed Default Admin
    init_db(seed_admin=True)

    # 2. Display System Summary
    metrics = get_admin_dashboard_metrics()
    print("\n[Database Status]")
    print(f"Total Registered Students: {metrics['total_students']}")
    print(f"Total Administrators:      {metrics['total_admins']}")
    print(f"Total Prediction Records:  {metrics['total_predictions']}")

    print("\n[Active Administrators]")
    admins = get_all_admins()
    for idx, a in enumerate(admins, 1):
        print(f"  {idx}. {a['full_name']} <{a['email']}> (Role: {a.get('role', 'ADMIN')})")

    print("\n" + "=" * 70)
    print("DEFAULT CREDENTIALS:")
    print("  Administrator:")
    print("    Email:    admin@pedagogy.edu")
    print("    Password: Admin@Pedagogy2026")
    print("=" * 70)
