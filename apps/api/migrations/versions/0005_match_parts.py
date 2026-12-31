"""match parts: one match filmed in several parts, and a match that is only part of a video

Revision ID: 0005
Revises: 0004
"""

from alembic import op
import sqlalchemy as sa


revision = '0005'
down_revision = '0004'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        'match_groups',
        sa.Column('id', sa.String(length=36), nullable=False),
        sa.Column('workspace_id', sa.String(length=36), nullable=False),
        sa.Column('name', sa.String(length=200), nullable=False),
        sa.Column('created_by', sa.String(length=36), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(['created_by'], ['users.id']),
        sa.ForeignKeyConstraint(['workspace_id'], ['workspaces.id'], ondelete='CASCADE'),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_match_groups_workspace_id', 'match_groups', ['workspace_id'])
    if op.get_bind().dialect.name == 'sqlite':
        # Added in place: SQLite would otherwise have to rebuild `matches`, which every other table points at.
        op.execute("ALTER TABLE matches ADD COLUMN group_id VARCHAR(36) REFERENCES match_groups(id) ON DELETE SET NULL")
    else:
        op.add_column('matches', sa.Column('group_id', sa.String(length=36), nullable=True))
        op.create_foreign_key('fk_matches_group', 'matches', 'match_groups', ['group_id'], ['id'], ondelete='SET NULL')
    for name in ('group_position', 'clip_start_ms', 'clip_end_ms'):
        op.add_column('matches', sa.Column(name, sa.Integer(), nullable=True))
    op.create_index('ix_matches_group_id', 'matches', ['group_id'])


def downgrade() -> None:
    op.drop_index('ix_matches_group_id', table_name='matches')
    if op.get_bind().dialect.name != 'sqlite':
        op.drop_constraint('fk_matches_group', 'matches', type_='foreignkey')
    with op.batch_alter_table('matches', schema=None) as batch_op:
        for name in ('clip_end_ms', 'clip_start_ms', 'group_position', 'group_id'):
            batch_op.drop_column(name)
    op.drop_index('ix_match_groups_workspace_id', table_name='match_groups')
    op.drop_table('match_groups')
