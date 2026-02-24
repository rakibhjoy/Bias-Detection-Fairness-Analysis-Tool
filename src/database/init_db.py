"""
Database initialization script.
Run: python -m src.database.init_db
"""

import asyncio


async def main():
    """Initialize database tables."""
    from .models import init_database
    print("Initializing database...")
    await init_database()
    print("Database initialized successfully.")


if __name__ == "__main__":
    asyncio.run(main())
