"""track identity: who named a track, how sure, and the clothing description used to name it

Revision ID: 0002
Revises: 0001
"""

from alembic import op
import sqlalchemy as sa


revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table('tracks', schema=None) as batch_op:
        batch_op.add_column(sa.Column('assigned_by', sa.String(length=10), nullable=True))
        batch_op.add_column(sa.Column('assign_confidence', sa.Float(), nullable=True))
        batch_op.add_column(sa.Column('assign_reason', sa.String(length=200), nullable=True))
        batch_op.add_column(sa.Column('appearance', sa.JSON(), nullable=True))
    # every name given before this revision was given by a person
    op.execute("UPDATE tracks SET assigned_by = 'person' WHERE match_player_id IS NOT NULL")


def downgrade() -> None:
    with op.batch_alter_table('tracks', schema=None) as batch_op:
        batch_op.drop_column('appearance')
        batch_op.drop_column('assign_reason')
        batch_op.drop_column('assign_confidence')
        batch_op.drop_column('assigned_by')
