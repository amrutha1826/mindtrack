"""
fix_users.py  —  Run this ONCE in your project folder (same folder as app.py)
─────────────────────────────────────────────────────────────────────────────
What it does:
  1. Removes ghost mentee IDs from mentor's mentees list
     (IDs like "567", "183" that don't exist as user accounts)
  2. Adds missing mentees who have mentor=X in their record
     but are not in X's mentees list  (fixes sowmya missing from dashboard)
  3. Deletes orphan history files in data/history/ for non-existent users
     (removes 567.json, 183.json etc.)
  4. Ensures no duplicate names exist (flags them — does NOT delete)

Usage:
    python fix_users.py
"""

import json, os, glob

USERS_FILE   = "users.json"
HISTORY_DIR  = os.path.join("data", "history")


def load():
    if not os.path.exists(USERS_FILE):
        print(f"ERROR: {USERS_FILE} not found. Run this script from your project folder.")
        return None
    with open(USERS_FILE) as f:
        return json.load(f)

def save(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)


def main():
    users = load()
    if users is None:
        return

    changed = False
    print(f"Loaded {USERS_FILE} — {len(users)} accounts found.\n")

    # ── STEP 1: Remove ghost IDs from every mentor's mentees list ──
    for uid, u in list(users.items()):
        if u.get("role") != "mentor":
            continue
        original = list(u.get("mentees", []))
        clean = [
            m for m in original
            if m in users and users[m].get("role") == "mentee"
        ]
        ghosts = [m for m in original if m not in clean]
        if ghosts:
            print(f"  [MENTOR {uid}] Removing ghost mentee IDs: {ghosts}")
            users[uid]["mentees"] = clean
            changed = True
        else:
            print(f"  [MENTOR {uid}] mentees list OK — {len(clean)} mentees")

    # ── STEP 2: Add orphan mentees missing from mentor's list ──
    print()
    for uid, u in list(users.items()):
        if u.get("role") != "mentee":
            continue
        mentor_id = u.get("mentor", "")
        if not mentor_id:
            continue
        if mentor_id not in users:
            print(f"  [MENTEE {uid}] mentor '{mentor_id}' does not exist in users.json — skipping")
            continue
        if uid not in users[mentor_id].get("mentees", []):
            print(f"  [MENTEE {uid} / {u.get('name')}] was missing from mentor {mentor_id}'s list — ADDED")
            users[mentor_id].setdefault("mentees", []).append(uid)
            changed = True

    # ── STEP 3: Delete orphan history files ──
    print()
    valid_ids = set(users.keys())
    if os.path.exists(HISTORY_DIR):
        for fpath in glob.glob(os.path.join(HISTORY_DIR, "*.json")):
            fname = os.path.splitext(os.path.basename(fpath))[0]
            if fname not in valid_ids:
                os.remove(fpath)
                print(f"  [HISTORY] Deleted orphan file: {fpath}  (no matching user account)")
    else:
        print(f"  [HISTORY] {HISTORY_DIR} not found — skipping")

    # ── STEP 4: Flag duplicate names ──
    print()
    name_map = {}
    for uid, u in users.items():
        n = u.get("name", "").lower()
        name_map.setdefault(n, []).append(uid)
    dupes = {n: ids for n, ids in name_map.items() if len(ids) > 1}
    if dupes:
        print("  [WARNING] Duplicate names detected (same name, different IDs):")
        for n, ids in dupes.items():
            print(f"    '{n}' → used by: {ids}")
        print("  These will NOT cause crashes but you should rename one of them.")
    else:
        print("  [NAMES] No duplicate names found — all good.")

    # ── Save ──
    if changed:
        save(users)
        print(f"\n✅ users.json updated and saved.")
    else:
        print(f"\n✅ No changes needed — users.json was already clean.")

    # ── Final state ──
    print("\n── Final mentor mentees lists ──")
    for uid, u in users.items():
        if u.get("role") == "mentor":
            print(f"  {uid} ({u.get('name')}) → mentees: {u.get('mentees', [])}")


if __name__ == "__main__":
    main()