"""camera view: whole court or one side, whether the camera moved, and which players it sees

Revision ID: 0004
Revises: 0003
"""

from alembic import op
import sqlalchemy as sa


revision = '0004'
down_revision = '0003'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('matches', sa.Column('view', sa.String(length=10), nullable=False, server_default='full'))
    op.add_column('matches', sa.Column('camera_moved', sa.Boolean(), nullable=True))
    op.add_column('matches', sa.Column('camera_still', sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column('match_players', sa.Column('in_view', sa.Boolean(), nullable=False, server_default=sa.true()))


def downgrade() -> None:
    with op.batch_alter_table('match_players', schema=None) as batch_op:
        batch_op.drop_column('in_view')
    with op.batch_alter_table('matches', schema=None) as batch_op:
        batch_op.drop_column('camera_still')
        batch_op.drop_column('camera_moved')
        batch_op.drop_column('view')
