"""Temporal knowledge graph helpers for narrative state."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional

from neo4j import GraphDatabase

from narrative_system.config import get_settings


@dataclass
class Entity:
    entity_id: str
    entity_type: str
    properties: dict


@dataclass
class Event:
    event_id: str
    timestamp: str
    properties: dict


class GraphMemory:
    """Wrap Neo4j driver with schema-aware helpers."""

    def __init__(self) -> None:
        settings = get_settings()
        self._driver = GraphDatabase.driver(settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password))
        self._bootstrap_schema()

    def close(self) -> None:
        self._driver.close()

    def _bootstrap_schema(self) -> None:
        cypher = """
        CREATE CONSTRAINT IF NOT EXISTS
        FOR (c:Character)
        REQUIRE c.entity_id IS UNIQUE;
        CREATE CONSTRAINT IF NOT EXISTS
        FOR (l:Location)
        REQUIRE l.entity_id IS UNIQUE;
        CREATE CONSTRAINT IF NOT EXISTS
        FOR (i:Item)
        REQUIRE i.entity_id IS UNIQUE;
        CREATE CONSTRAINT IF NOT EXISTS
        FOR (e:Event)
        REQUIRE e.event_id IS UNIQUE;
        """
        with self._driver.session() as session:
            session.run(cypher)

    def upsert_entities(self, entities: Iterable[Entity]) -> None:
        query = """
        UNWIND $entities AS entity
        MERGE (n:Entity {entity_id: entity.entity_id})
        SET n += entity.properties,
            n.entity_type = entity.entity_type,
            n.updated_at = datetime()
        WITH n, entity
        CALL apoc.create.addLabels(n, [entity.entity_type])
        YIELD node
        RETURN count(node) as updated
        """
        with self._driver.session() as session:
            session.run(query, entities=[entity.__dict__ for entity in entities])

    def upsert_events(self, events: Iterable[Event]) -> None:
        query = """
        UNWIND $events AS event
        MERGE (e:Event {event_id: event.event_id})
          SET e += event.properties,
              e.timestamp = datetime(event.timestamp)
        WITH e, event
        UNWIND event.properties.participants AS participant
        MATCH (p:Entity {entity_id: participant})
        MERGE (p)-[:PARTICIPATED_IN]->(e)
        RETURN count(e)
        """
        payload = [
            {"event_id": event.event_id, "timestamp": event.timestamp, "properties": event.properties} for event in events
        ]
        with self._driver.session() as session:
            session.run(query, events=payload)

    def record_knowledge(self, character_id: str, fact_id: str, timestamp: str) -> None:
        query = """
        MATCH (c:Character {entity_id: $character_id})
        MATCH (f:Fact {entity_id: $fact_id})
        MERGE (c)-[r:KNOWS_ABOUT]->(f)
          SET r.seen_at = datetime($timestamp)
        """
        with self._driver.session() as session:
            session.run(query, character_id=character_id, fact_id=fact_id, timestamp=timestamp)

    def check_temporal_conflicts(self) -> List[dict]:
        query = """
        MATCH (c:Character)-[:PARTICIPATED_IN]->(e1:Event)
        MATCH (c)-[:PARTICIPATED_IN]->(e2:Event)
        WHERE e1.timestamp < e2.timestamp
        AND e1.location <> e2.location
        AND duration.between(e1.timestamp, e2.timestamp).minutes < 5
        RETURN c.entity_id AS character, e1.event_id AS from_event, e2.event_id AS to_event,
               "Impossible travel speed" AS reason
        """
        with self._driver.session() as session:
            records = session.run(query)
            return [record.data() for record in records]

    def latest_state_snapshot(self) -> List[dict]:
        query = """
        MATCH (e:Entity)
        OPTIONAL MATCH (e)-[r:PARTICIPATES_IN|LOCATED_AT|KNOWS_ABOUT]->(m)
        RETURN e.entity_id AS id, e.entity_type AS type, e AS properties,
               collect({rel: type(r), target: m.entity_id}) AS edges
        """
        with self._driver.session() as session:
            return [record.data() for record in session.run(query)]
