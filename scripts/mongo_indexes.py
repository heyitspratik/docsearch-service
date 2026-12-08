"""Create MongoDB's indexes; run once per deploy by the migrate container.

    docker compose run --rm migrate

Safe to run again: an index that already exists is left as it is.
"""

import asyncio

from app.clients.mongo.client import mongo_client
from app.db.services import ChatDBService, MessageDBService
from app.log import configure_logging, get_logger
from app.settings import get_settings

logger = get_logger(__name__)


async def create_indexes() -> None:
    """Open MongoDB, create the chat and message indexes, close it."""
    await mongo_client.init_mongo()
    try:
        await ChatDBService(mongo_client.database).ensure_indexes()
        await MessageDBService(mongo_client.database).ensure_indexes()
    finally:
        await mongo_client.close()


def main() -> None:
    """Create the indexes and log it."""
    configure_logging(get_settings())
    asyncio.run(create_indexes())
    logger.info("MongoDB indexes are in place")


if __name__ == "__main__":
    main()
