"""Knowledge graph: NetworkX (dev) and Neo4j (prod) behind one protocol.

The graph earns its place only if you actually traverse it. The query that
justifies it looks like: "which companies are two hops from a supplier that
just guided down?" -- that is not answerable by vector search over chunks,
because no single chunk contains the chain.

Edges carry `as_of` so traversal can be restricted to the state of the world
at a past date.
"""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Protocol, runtime_checkable

from alpha.config import Settings, get_settings
from alpha.schemas import GraphEdge, GraphNode, NodeLabel
from alpha.utils import ensure_utc, to_utc


@runtime_checkable
class KnowledgeGraph(Protocol):
    def upsert_nodes(self, nodes: list[GraphNode]) -> int: ...
    def upsert_edges(self, edges: list[GraphEdge]) -> int: ...
    def neighbours(
        self, node_id: str, *, hops: int = 1, as_of: datetime | None = None,
        relations: list[str] | None = None,
    ) -> list[GraphEdge]: ...
    def find_node(self, name: str, label: NodeLabel | None = None) -> GraphNode | None: ...
    def get_node(self, node_id: str) -> GraphNode | None: ...


class NetworkXGraph:
    def __init__(self) -> None:
        import networkx as nx

        self.g = nx.MultiDiGraph()
        self._by_name: dict[str, str] = {}

    def upsert_nodes(self, nodes: list[GraphNode]) -> int:
        for n in nodes:
            self.g.add_node(n.node_id, label=n.label.value, name=n.name, **n.props)
            self._by_name[self._key(n.name, n.label)] = n.node_id
        return len(nodes)

    def upsert_edges(self, edges: list[GraphEdge]) -> int:
        for e in edges:
            edge_key = (e.relation, e.as_of.isoformat(), e.doc_id)
            self.g.add_edge(
                e.source_id, e.target_id, key=edge_key,
                relation=e.relation, as_of=to_utc(e.as_of), doc_id=e.doc_id,
                confidence=e.confidence, **e.props,
            )
        return len(edges)

    def neighbours(
        self, node_id: str, *, hops: int = 1, as_of: datetime | None = None,
        relations: list[str] | None = None,
    ) -> list[GraphEdge]:
        if node_id not in self.g:
            return []
        as_of = ensure_utc(as_of)
        out: list[GraphEdge] = []
        seen: set[str] = {node_id}
        frontier: deque[tuple[str, int]] = deque([(node_id, 0)])

        while frontier:
            current, depth = frontier.popleft()
            if depth >= hops:
                continue
            # undirected traversal: "supplier of" is as useful read backwards
            incident: list[tuple[str, str, str, dict]] = [
                (current, v, v, d) for _, v, d in self.g.out_edges(current, data=True)
            ] + [(u, current, u, d) for u, _, d in self.g.in_edges(current, data=True)]

            for src, tgt, nbr, data in incident:
                if as_of and data["as_of"] > as_of:
                    continue
                if relations and data["relation"] not in relations:
                    continue
                props = {
                    k: v
                    for k, v in data.items()
                    if k not in ("relation", "as_of", "doc_id", "confidence")
                }
                out.append(
                    GraphEdge(
                        source_id=src, target_id=tgt, relation=data["relation"],
                        as_of=data["as_of"], doc_id=data.get("doc_id"),
                        confidence=data.get("confidence", 1.0),
                        props=props,
                    )
                )
                if nbr not in seen:
                    seen.add(nbr)
                    frontier.append((nbr, depth + 1))
        return out

    def find_node(self, name: str, label: NodeLabel | None = None) -> GraphNode | None:
        if label:
            nid = self._by_name.get(self._key(name, label))
        else:
            nid = next(
                (v for k, v in self._by_name.items() if k.split("::", 1)[1] == name.lower()),
                None,
            )
        if not nid or nid not in self.g:
            return None
        data = self.g.nodes[nid]
        props = {k: v for k, v in data.items() if k not in ("label", "name")}
        return GraphNode(node_id=nid, label=NodeLabel(data["label"]), name=data["name"], props=props)

    def get_node(self, node_id: str) -> GraphNode | None:
        if node_id not in self.g:
            return None
        data = self.g.nodes[node_id]
        props = {k: v for k, v in data.items() if k not in ("label", "name")}
        return GraphNode(node_id=node_id, label=NodeLabel(data["label"]), name=data["name"], props=props)

    def all_nodes(self) -> list[GraphNode]:
        out: list[GraphNode] = []
        for nid, data in self.g.nodes(data=True):
            props = {k: v for k, v in data.items() if k not in ("label", "name")}
            out.append(
                GraphNode(node_id=nid, label=NodeLabel(data["label"]), name=data["name"], props=props)
            )
        return out

    def all_edges(self) -> list[GraphEdge]:
        out: list[GraphEdge] = []
        for src, tgt, data in self.g.edges(data=True):
            props = {
                k: v
                for k, v in data.items()
                if k not in ("relation", "as_of", "doc_id", "confidence")
            }
            out.append(
                GraphEdge(
                    source_id=src,
                    target_id=tgt,
                    relation=data["relation"],
                    as_of=data["as_of"],
                    doc_id=data.get("doc_id"),
                    confidence=data.get("confidence", 1.0),
                    props=props,
                )
            )
        return out

    def stats(self) -> dict[str, int]:
        return {"nodes": self.g.number_of_nodes(), "edges": self.g.number_of_edges()}

    @staticmethod
    def _key(name: str, label: NodeLabel) -> str:
        return f"{label.value}::{name.lower()}"


class Neo4jGraph:
    def __init__(self, settings: Settings | None = None) -> None:
        from neo4j import GraphDatabase

        s = settings or get_settings()
        self._driver = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password))

    def close(self) -> None:
        self._driver.close()

    def ping(self) -> tuple[bool, str | None]:
        try:
            self._driver.verify_connectivity()
            return True, None
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def upsert_nodes(self, nodes: list[GraphNode]) -> int:
        query = """
        UNWIND $rows AS row
        MERGE (n:Entity {node_id: row.node_id})
        SET n.name = row.name, n.label = row.label, n += row.props
        """
        with self._driver.session() as session:
            session.run(query, rows=[n.model_dump(mode="json") for n in nodes])
        return len(nodes)

    def upsert_edges(self, edges: list[GraphEdge]) -> int:
        query = """
        UNWIND $rows AS row
        MATCH (a:Entity {node_id: row.source_id})
        MATCH (b:Entity {node_id: row.target_id})
        MERGE (a)-[r:REL {relation: row.relation, doc_id: row.doc_id}]->(b)
        SET r.as_of = datetime(row.as_of), r.confidence = row.confidence, r += row.props
        """
        with self._driver.session() as session:
            session.run(query, rows=[e.model_dump(mode="json") for e in edges])
        return len(edges)

    def neighbours(
        self, node_id: str, *, hops: int = 1, as_of: datetime | None = None,
        relations: list[str] | None = None,
    ) -> list[GraphEdge]:
        as_of = ensure_utc(as_of)
        query = f"""
        MATCH path = (a:Entity {{node_id: $node_id}})-[rels:REL*1..{max(1, hops)}]-(b:Entity)
        WHERE ($as_of IS NULL OR ALL(r IN rels WHERE r.as_of <= datetime($as_of)))
          AND ($relations IS NULL OR ALL(r IN rels WHERE r.relation IN $relations))
        UNWIND rels AS r
        RETURN DISTINCT startNode(r).node_id AS source_id, endNode(r).node_id AS target_id,
               r.relation AS relation, toString(r.as_of) AS as_of,
               r.doc_id AS doc_id, r.confidence AS confidence,
               properties(r) AS raw_props
        LIMIT 200
        """
        with self._driver.session() as session:
            rows = session.run(
                query,
                node_id=node_id,
                as_of=as_of.isoformat() if as_of else None,
                relations=relations,
            ).data()
        out: list[GraphEdge] = []
        for r in rows:
            raw_props = r.pop("raw_props", {}) or {}
            props = {
                k: v for k, v in raw_props.items()
                if k not in ("relation", "as_of", "doc_id", "confidence")
            }
            out.append(GraphEdge(**r, props=props))
        return out

    def find_node(self, name: str, label: NodeLabel | None = None) -> GraphNode | None:
        query = """
        MATCH (n:Entity)
        WHERE toLower(n.name) = toLower($name)
          AND ($label IS NULL OR n.label = $label)
        RETURN n.node_id AS node_id, n.name AS name, n.label AS label, properties(n) AS raw_props LIMIT 1
        """
        with self._driver.session() as session:
            row = session.run(query, name=name, label=label.value if label else None).single()
        if not row:
            return None
        raw_props = row.get("raw_props") or {}
        props = {k: v for k, v in raw_props.items() if k not in ("node_id", "name", "label")}
        return GraphNode(node_id=row["node_id"], label=NodeLabel(row["label"]), name=row["name"], props=props)

    def get_node(self, node_id: str) -> GraphNode | None:
        query = """
        MATCH (n:Entity {node_id: $node_id})
        RETURN n.node_id AS node_id, n.name AS name, n.label AS label, properties(n) AS raw_props LIMIT 1
        """
        with self._driver.session() as session:
            row = session.run(query, node_id=node_id).single()
        if not row:
            return None
        raw_props = row.get("raw_props") or {}
        props = {k: v for k, v in raw_props.items() if k not in ("node_id", "name", "label")}
        return GraphNode(node_id=row["node_id"], label=NodeLabel(row["label"]), name=row["name"], props=props)


def get_graph(settings: Settings | None = None) -> KnowledgeGraph:
    s = settings or get_settings()
    if s.graph_backend == "neo4j":
        return Neo4jGraph(s)
    return NetworkXGraph()
