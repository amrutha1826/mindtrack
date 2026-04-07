import sqlite3

DB = "students.db"


def get_conn():
    return sqlite3.connect(DB)


def init_db():

    conn = get_conn()
    c = conn.cursor()

    c.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        email TEXT,
        password TEXT,
        role TEXT,
        mentor_id INTEGER
    )
    """)

    c.execute("""
    CREATE TABLE IF NOT EXISTS sessions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER,
        date TEXT,
        study_ratio REAL,
        risk_level TEXT,
        trend TEXT,
        study_minutes REAL,
        distraction_minutes REAL
    )
    """)

    conn.commit()
    conn.close()
def seed_users():
    
    conn = get_conn()
    c = conn.cursor()

    c.execute("""
    INSERT INTO users(name,email,password,role)
    VALUES('Dr Mentor','mentor@mail.com','123','mentor')
    """)

    mentor_id = c.lastrowid

    c.execute("""
    INSERT INTO users(name,email,password,role,mentor_id)
    VALUES('Amrutha','student@mail.com','123','student',?)
    """,(mentor_id,))

    conn.commit()
    conn.close()