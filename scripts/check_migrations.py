"""Exercise immutable migrations in a disposable PostgreSQL schema."""
import uuid

from alembic import command
from alembic.config import Config
from sqlalchemy import inspect, text

from app.db import engine


def main():
    schema = 'vista_test_' + uuid.uuid4().hex
    with engine.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA {schema}'))
    try:
        with engine.connect() as connection:
            connection.execute(text(f'SET search_path TO {schema}'))
            connection.commit()
            config = Config('alembic.ini')
            config.attributes['connection'] = connection
            command.upgrade(config, 'head')
            assert {'videos','analysis_jobs','incidents','alerts'} <= set(inspect(connection).get_table_names())
            command.downgrade(config, 'base')
            assert 'videos' not in inspect(connection).get_table_names()
            command.upgrade(config, 'head')
            assert 'videos' in inspect(connection).get_table_names()
        print('PASS: PostgreSQL migration upgrade, downgrade, upgrade in isolated schema')
    finally:
        with engine.begin() as connection:
            connection.execute(text(f'DROP SCHEMA {schema} CASCADE'))


if __name__=='__main__':
    main()
