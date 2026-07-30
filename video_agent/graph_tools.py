"""Strands tools for Neo4j — schema introspection plus read/write Cypher."""

from neo4j import GraphDatabase
from strands import tool

from .config import cfg

_driver = None


def get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            cfg.neo4j_uri, auth=(cfg.neo4j_user, cfg.neo4j_password)
        )
    return _driver


def run_cypher(query: str, params: dict | None = None) -> list[dict]:
    with get_driver().session(database=cfg.neo4j_database) as session:
        return [r.data() for r in session.run(query, params or {})]


@tool
def graph_schema() -> str:
    """Return the current Neo4j schema: node labels, relationship types, properties.

    Call this FIRST, before writing any Cypher, so your query matches reality.
    """
    try:
        labels = run_cypher("CALL db.labels() YIELD label RETURN collect(label) AS l")
        rels = run_cypher(
            "CALL db.relationshipTypes() YIELD relationshipType "
            "RETURN collect(relationshipType) AS r"
        )
        props = run_cypher(
            "CALL db.schema.nodeTypeProperties() YIELD nodeLabels, propertyName "
            "RETURN nodeLabels, collect(propertyName) AS props"
        )
    except Exception as e:
        return f"Error reading schema: {type(e).__name__}: {e}"

    lines = [
        f"Labels: {labels[0]['l'] if labels else []}",
        f"Relationship types: {rels[0]['r'] if rels else []}",
        "Node properties:",
    ]
    for row in props:
        lines.append(f"  {row['nodeLabels']}: {row['props']}")
    return "\n".join(lines)


@tool
def query_graph(cypher: str) -> str:
    """Run a READ-ONLY Cypher query against Neo4j and return the rows.

    Use graph_schema() first to learn the labels and relationships available.
    Writes are rejected — use write_graph for those.

    Args:
        cypher: A Cypher read query, e.g. "MATCH (p:Person) RETURN p.name LIMIT 10".
    """
    banned = ("CREATE", "MERGE", "DELETE", "SET", "REMOVE", "DROP", "DETACH")
    if any(w in cypher.upper() for w in banned):
        return "Error: write operation detected. Use write_graph instead."
    try:
        rows = run_cypher(cypher)
    except Exception as e:
        return f"Cypher error: {type(e).__name__}: {e}"
    if not rows:
        return "Query returned no rows."
    return "\n".join(str(r) for r in rows[:50])


@tool
def write_graph(cypher: str) -> str:
    """Run a WRITE Cypher query against Neo4j (CREATE / MERGE / SET / DELETE).

    Use this to persist entities and relationships extracted from video analysis.

    Args:
        cypher: A Cypher write query, e.g.
            "MERGE (p:Person {name:'Ada'}) MERGE (v:Video {id:'abc'})
             MERGE (p)-[:APPEARS_IN {start:12.0}]->(v)".
    """
    try:
        rows = run_cypher(cypher)
    except Exception as e:
        return f"Cypher error: {type(e).__name__}: {e}"
    return f"OK. {len(rows)} row(s) returned."


NEO4J_TOOLS = [graph_schema, query_graph, write_graph]
