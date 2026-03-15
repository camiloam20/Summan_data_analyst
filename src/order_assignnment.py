import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from sklearn.preprocessing import MinMaxScaler
from pulp import (
    PULP_CBC_CMD,
    LpBinary,
    LpMaximize,
    LpProblem,
    LpStatus,
    LpVariable,
    lpSum,
    value,
)


_DEFAULT_CLASIFICACION_MAP: dict[str, float] = {
    "Confianza": 1.00,
    "Oportunidad": 0.67,
    "Potenciales": 0.33,
    "Acompañamiento": 0.10,
}
_DEFAULT_W_EXP: float = 0.65
_DEFAULT_W_IMP: float = 0.35


@dataclass
class ScenarioResult:
    """
    Container for the results of an assignment optimization scenario.

    This object stores the outputs generated after solving the assignment
    optimization model, including the assignment solution, aggregated
    statistics, performance metrics, and optional sequencing results.

    Attributes:
        nombre : str
            Name or label of the scenario (e.g., "Base", "Capacidad - 20%", etc.).

        asignacion : pd.DataFrame
            DataFrame containing the order-to-provider assignments produced
            by the optimization model.

        resumen_tipos : pd.DataFrame
            Aggregated summary by product type, including demand, capacity,
            coverage percentage, and demand/capacity ratio.

        metricas : dict
            Dictionary containing high-level performance metrics such as:
            number of assigned orders, coverage percentage, and objective value.

        secuencia : pd.DataFrame, optional
            Sequenced assignments using the scheduling rule (WSPT). This is
            added after running the sequencing step.
    """
    nombre: str
    asignacion: pd.DataFrame
    resumen_tipos: pd.DataFrame
    metricas: dict
    secuencia: pd.DataFrame = field(default_factory=pd.DataFrame)


class AssignmentSystem:
    """
    Optimization system for assigning production orders to supplier workshops.

    The system implements a full pipeline that loads operational data,
    builds supplier scores based on historical experience and strategic
    classification, and solves a global Mixed Integer Linear Programming
    (MILP) assignment model.
    """

    def __init__(
        self,
        ordenes_path: str | Path,
        proveedores_path: str | Path,
        historial_path: str | Path,
        capacidad_path: str | Path,
        clasificacion_map: Optional[dict[str, float]] = None,
        w_experiencia: float = _DEFAULT_W_EXP,
        w_importancia: float = _DEFAULT_W_IMP,
        solver_time_limit: int = 120,
    ) -> None:
        """
        Initializes the AssignmentSystem with dataset paths and scoring parameters.

        Args:
            ordenes_path : str or Path
                Path to the CSV file containing production orders.

            proveedores_path : str or Path
                Path to the CSV file containing supplier information and product types.

            historial_path : str or Path
                Path to the CSV file containing historical production records.

            capacidad_path : str or Path
                Path to the CSV file containing supplier production capacity.

            clasificacion_map : dict[str, float], optional
                Mapping from supplier classification to importance score.
                If None, a default ordinal mapping is used.

            w_experiencia : float, default=0.65
                Weight assigned to the experience score component.

            w_importancia : float, default=0.35
                Weight assigned to the strategic importance score component.

            solver_time_limit : int, default=120
                Maximum solver runtime (seconds) for the MILP optimization.
        """
        self.ordenes_path = Path(ordenes_path)
        self.proveedores_path = Path(proveedores_path)
        self.historial_path = Path(historial_path)
        self.capacidad_path = Path(capacidad_path)

        self.clasificacion_map = clasificacion_map or _DEFAULT_CLASIFICACION_MAP
        self.w_experiencia = w_experiencia
        self.w_importancia = w_importancia
        self.solver_time_limit = solver_time_limit

        self.ordenes: pd.DataFrame = pd.DataFrame()
        self.proveedores: pd.DataFrame = pd.DataFrame()
        self.historial: pd.DataFrame = pd.DataFrame()
        self.capacidad: pd.DataFrame = pd.DataFrame()
        self.cap_activa: pd.DataFrame = pd.DataFrame()
        self.cap_dict: dict = {}
        self.score_df: pd.DataFrame = pd.DataFrame()
        self.score_lookup: dict = {}
        self.tipo_to_prov: dict = {}
        self.ordenes_validas: pd.DataFrame = pd.DataFrame()
        self.ordenes_sin_cobertura: pd.DataFrame = pd.DataFrame()

        self._scaler = MinMaxScaler()
        self._loaded = False
        self._scored = False

    def load_data(self) -> "AssignmentSystem":
        """
        Loads and standardizes the input datasets required for optimization.

        The method reads the four CSV files provided during initialization
        and standardizes their column names. It also filters suppliers with
        zero capacity and builds a capacity dictionary used by the optimizer.

        Returns:
            AssignmentSystem
                The current instance, enabling method chaining.
        """
        self.ordenes = pd.read_csv(self.ordenes_path)
        self.ordenes.columns = [
            "id_orden", "unidades", "material", "tipo_producto",
            "sam", "prioridad", "minutos",
        ]

        self.proveedores = pd.read_csv(self.proveedores_path)
        self.proveedores.columns = ["id_prov", "clasificacion", "tipo_producto"]
        self.proveedores = self.proveedores.drop_duplicates(
            subset=["id_prov", "tipo_producto"]
        )

        self.historial = pd.read_csv(self.historial_path)
        self.historial.columns = ["id_prov", "material_hist", "unidades_fab"]

        self.capacidad = pd.read_csv(self.capacidad_path)
        self.capacidad.columns = ["id_prov", "capacidad_min"]

        self.cap_activa = self.capacidad[self.capacidad["capacidad_min"] > 0].copy()
        self.cap_dict = dict(zip(self.cap_activa["id_prov"], self.cap_activa["capacidad_min"]))

        self._loaded = True
        return self


    def build_scores(self) -> "AssignmentSystem":
        """
        Builds the composite supplier score for each (product_type, supplier) pair.

        The final score is defined as:

            score = w_experiencia * experience_score +
                    w_importancia * importance_score

        Experience score:
            Historical production records are used to estimate the supplier's
            experience per product type. When the product type of a historical
            material is unknown, it is inferred using suppliers that produce
            only one product type as anchors. Remaining ambiguous materials
            are distributed proportionally across the supplier's product types.

            The experience score is normalized within each product type using
            a MinMax scaling applied to log-transformed production volumes.

        Importance score:
            An ordinal score derived from the supplier's strategic classification
            (Confianza, Oportunidad, Potencial, Acompañamiento).

        Returns:
            AssignmentSystem
                The current instance with computed score tables and lookup structures.
        """
        self._check_loaded()

        tipos_por_prov = (
            self.proveedores
            .groupby("id_prov")["tipo_producto"]
            .apply(list)
            .reset_index(name="tipos")
            .assign(n_tipos=lambda df: df["tipos"].str.len())
        )

        prov_1tipo_ids = tipos_por_prov[tipos_por_prov["n_tipos"] == 1]["id_prov"]
        prov_1tipo_map = (
            self.proveedores[self.proveedores["id_prov"].isin(prov_1tipo_ids)]
            .drop_duplicates("id_prov")[["id_prov", "tipo_producto"]]
        )
        hist_1tipo = (
            self.historial[self.historial["id_prov"].isin(prov_1tipo_ids)]
            .merge(prov_1tipo_map, on="id_prov", how="left")
        )
        mat_sin_conflicto = (
            hist_1tipo.groupby("material_hist")["tipo_producto"]
            .nunique()
            .pipe(lambda s: s[s == 1].index)
        )
        material_tipo_map = (
            hist_1tipo[hist_1tipo["material_hist"].isin(mat_sin_conflicto)]
            .drop_duplicates("material_hist")
            .set_index("material_hist")["tipo_producto"]
            .to_dict()
        )

        hist = self.historial.copy()
        hist["tipo_inferido"] = hist["material_hist"].map(material_tipo_map)

        exp_confirmada = (
            hist[hist["tipo_inferido"].notna()]
            .groupby(["id_prov", "tipo_inferido"])["unidades_fab"]
            .sum()
            .reset_index()
            .rename(columns={"tipo_inferido": "tipo_producto", "unidades_fab": "exp_tipo"})
        )
        exp_residual = (
            hist[hist["tipo_inferido"].isna()]
            .groupby("id_prov")["unidades_fab"]
            .sum()
            .reset_index(name="exp_residual")
        )

        exp_por_tipo = (
            tipos_por_prov
            .explode("tipos")
            .rename(columns={"tipos": "tipo_producto"})
            .merge(exp_confirmada[["id_prov", "tipo_producto", "exp_tipo"]],
                   on=["id_prov", "tipo_producto"], how="left")
            .merge(exp_residual, on="id_prov", how="left")
        )
        exp_por_tipo["exp_tipo"] = exp_por_tipo.apply(
            lambda r: r["exp_tipo"]
                      if pd.notna(r["exp_tipo"]) and r["exp_tipo"] > 0
                      else (r["exp_residual"] / r["n_tipos"]
                            if pd.notna(r["exp_residual"]) else 0),
            axis=1,
        ).fillna(0)
        exp_por_tipo["score_experiencia"] = (
            exp_por_tipo.groupby("tipo_producto")["exp_tipo"]
            .transform(lambda x: self._scaler.fit_transform(
                np.log1p(x.values.reshape(-1, 1))
            ).flatten())
        )

        self.score_df = (
            self.proveedores[self.proveedores["id_prov"].isin(self.cap_dict)]
            .assign(score_importancia=lambda df:
                    df["clasificacion"].map(self.clasificacion_map).fillna(0))
            .merge(
                exp_por_tipo[["id_prov", "tipo_producto", "score_experiencia"]],
                on=["id_prov", "tipo_producto"],
                how="left",
            )
            .assign(
                score_experiencia=lambda df: df["score_experiencia"].fillna(0),
                score_compuesto=lambda df: (
                    self.w_experiencia * df["score_experiencia"]
                    + self.w_importancia * df["score_importancia"]
                ),
            )
        )

        self.score_lookup = {
            (row.tipo_producto, row.id_prov): row.score_compuesto
            for row in self.score_df.itertuples(index=False)
        }
        self.tipo_to_prov = (
            self.score_df.groupby("tipo_producto")["id_prov"].apply(list).to_dict()
        )

        tipos_cubiertos = set(self.tipo_to_prov.keys())
        self.ordenes_validas = (
            self.ordenes[self.ordenes["tipo_producto"].isin(tipos_cubiertos)]
            .reset_index(drop=True)
        )
        self.ordenes_sin_cobertura = (
            self.ordenes[~self.ordenes["tipo_producto"].isin(tipos_cubiertos)]
        )

        self._scored = True
        return self

    def optimize(
        self,
        cap_factor:            float          = 1.0,
        tipos_excluidos:       Optional[list] = None,
        proveedores_excluidos: Optional[list] = None,
        solo_prioridad_alta:   bool           = False,
    ) -> ScenarioResult:
        """
        Solves the global order assignment problem as a MILP.

        The model is formulated as a Generalized Assignment Problem (GAP)
        where each order can be assigned to at most one supplier and
        supplier capacity constraints are enforced across all product types.

        Decision Variables:
            y[o, p] = 1 if order o is assigned to supplier p, otherwise 0.

        Objective:
            Maximize the weighted value of assignments:
            sum(priority_o * supplier_score[o,p] * y[o,p])

        Constraints:
            1. Each order can be assigned to at most one supplier.
            2. The total minutes assigned to each supplier cannot exceed capacity.

        Args:
            cap_factor : float, default=1.0
                Capacity multiplier applied to all suppliers (used for scenario testing).

            tipos_excluidos : list, optional
                List of product types to exclude from the optimization.

            proveedores_excluidos : list, optional
                List of suppliers to remove from the available pool.

            solo_prioridad_alta : bool, default=False
                If True, only orders with priority = 3 are considered.

        Returns:
            ScenarioResult
                Object containing the assignment solution, aggregated results,
                and performance metrics.
        """
        self._check_scored()

        tipos_excl = set(tipos_excluidos or [])
        provs_excl = set(proveedores_excluidos or [])

        ords = self.ordenes_validas.copy()
        if tipos_excl:
            ords = ords[~ords["tipo_producto"].isin(tipos_excl)]
        if solo_prioridad_alta:
            ords = ords[ords["prioridad"] == 3.0]

        cap_dict_sc = {p: v for p, v in self.cap_dict.items() if p not in provs_excl}
        tipo_to_prov_sc = {
            t: [p for p in ps if p not in provs_excl and p in cap_dict_sc]
            for t, ps in self.tipo_to_prov.items()
            if t not in tipos_excl
        }
        tipo_to_prov_sc = {t: ps for t, ps in tipo_to_prov_sc.items() if ps}

        pares_validos: list[tuple] = [
            (o, p)
            for tipo, grupo in ords.groupby("tipo_producto")
            for o in grupo["id_orden"]
            for p in sorted(tipo_to_prov_sc.get(tipo, []))
        ]

        if not pares_validos:
            empty = pd.DataFrame()
            return ScenarioResult(
                nombre="base",
                asignacion=empty,
                resumen_tipos=empty,
                metricas={"ordenes_asignadas": 0, "ordenes_totales": len(ords),
                          "cobertura_pct": 0, "valor_objetivo": 0.0, "cap_factor": cap_factor},
            )

        prio_dict    = dict(zip(ords["id_orden"], ords["prioridad"]))
        minutos_dict = dict(zip(ords["id_orden"], ords["minutos"]))
        uni_dict     = dict(zip(ords["id_orden"], ords["unidades"]))
        tipo_dict    = dict(zip(ords["id_orden"], ords["tipo_producto"]))
        ORDENES      = ords["id_orden"].tolist()

        from collections import defaultdict
        orden_to_provs:  dict = defaultdict(list)
        prov_to_ordenes: dict = defaultdict(list)
        for o, p in pares_validos:
            orden_to_provs[o].append(p)
            prov_to_ordenes[p].append(o)

        prob = LpProblem("GAP_Global", LpMaximize)

        y = LpVariable.dicts("y", pares_validos, cat=LpBinary)

        prob += lpSum(
            prio_dict[o] * self.score_lookup.get((tipo_dict[o], p), 0) * y[(o, p)]
            for o, p in pares_validos
        ), "Valor_Total_Ponderado"

        for o in ORDENES:
            provs_o = orden_to_provs[o]
            if provs_o:
                prob += lpSum(y[(o, p)] for p in provs_o) <= 1, f"Max1Prov_{o}"

        for p, ordenes_p in prov_to_ordenes.items():
            prob += (
                lpSum(minutos_dict[o] * y[(o, p)] for o in ordenes_p)
                <= cap_dict_sc.get(p, 0) * cap_factor,
                f"Cap_{p}",
            )

        prob.solve(PULP_CBC_CMD(msg=0, timeLimit=self.solver_time_limit))
        status = LpStatus[prob.status]

        all_results: list[dict] = []
        if prob.status == 1:
            for o, p in pares_validos:
                if value(y[(o, p)]) and value(y[(o, p)]) > 0.5:
                    tipo = tipo_dict[o]
                    all_results.append({
                        "id_orden":      o,
                        "tipo_producto": tipo,
                        "id_prov":       p,
                        "prioridad":     prio_dict[o],
                        "minutos":       minutos_dict[o],
                        "unidades":      uni_dict[o],
                        "score_prov":    self.score_lookup.get((tipo, p), 0),
                        "valor_contrib": prio_dict[o] * self.score_lookup.get((tipo, p), 0),
                        "status_solver": status,
                    })

        asignacion_df = pd.DataFrame(all_results)
        resumen_df    = self._build_resumen(ords, asignacion_df, tipo_to_prov_sc, cap_dict_sc, status)

        n_asig_total = len(asignacion_df)
        n_total_ords = len(ords)
        metricas = {
            "ordenes_asignadas": n_asig_total,
            "ordenes_totales":   n_total_ords,
            "cobertura_pct":     n_asig_total / n_total_ords * 100 if n_total_ords > 0 else 0,
            "valor_objetivo":    asignacion_df["valor_contrib"].sum() if n_asig_total > 0 else 0.0,
            "cap_factor":        cap_factor,
        }

        return ScenarioResult(
            nombre="base",
            asignacion=asignacion_df,
            resumen_tipos=resumen_df,
            metricas=metricas,
        )

    def _build_resumen(
        self,
        ords:            pd.DataFrame,
        asignacion_df:   pd.DataFrame,
        tipo_to_prov_sc: dict,
        cap_dict_sc:     dict,
        status:          str,
    ) -> pd.DataFrame:
        """
        Builds a summary table by product type based on the optimization solution.

        The summary includes demand, available capacity, coverage percentage,
        and demand-to-capacity ratio for each product type.

        Args:
            ords : pd.DataFrame
                Orders included in the optimization model.

            asignacion_df : pd.DataFrame
                DataFrame containing the resulting assignments.

            tipo_to_prov_sc : dict
                Mapping from product type to available suppliers in the scenario.

            cap_dict_sc : dict
                Supplier capacity dictionary for the scenario.

            status : str
                Solver status string.

        Returns:
            pd.DataFrame
            Summary table with coverage and demand/capacity statistics.
        """
        resumen = []
        for tipo in sorted(ords["tipo_producto"].unique()):
            ords_tipo = ords[ords["tipo_producto"] == tipo]
            asig_tipo = asignacion_df[asignacion_df["tipo_producto"] == tipo] if not asignacion_df.empty else pd.DataFrame()
            provs_tipo = tipo_to_prov_sc.get(tipo, [])
            dem   = ords_tipo["minutos"].sum()
            cap_t = sum(cap_dict_sc.get(p, 0) for p in provs_tipo)
            resumen.append({
                "tipo_producto":     tipo,
                "ordenes_totales":   len(ords_tipo),
                "ordenes_asignadas": len(asig_tipo),
                "cobertura_pct":     len(asig_tipo) / len(ords_tipo) * 100,
                "demanda_min":       dem,
                "capacidad_min":     cap_t,
                "ratio_dc":          dem / cap_t if cap_t > 0 else np.inf,
                "status":            status,
            })
        return pd.DataFrame(resumen)

    @staticmethod
    def sequence(asignacion_df: pd.DataFrame) -> pd.DataFrame:
        """
        Sequences assigned orders for each supplier using the WSPT rule.

        WSPT (Weighted Shortest Processing Time) orders tasks by the ratio:

            priority / processing_time

        This rule minimizes the total weighted completion time of the schedule.

        Args:
            asignacion_df : pd.DataFrame
                DataFrame containing order assignments produced by the optimizer.

        Returns:
            pd.DataFrame
                Sequenced assignments including scheduling fields such as
                position, start time, finish time, and weighted completion time.
        """
        if asignacion_df.empty:
            return asignacion_df

        resultado = []
        for _, grupo in asignacion_df.groupby("id_prov"):
            g = grupo.copy()
            g["wspt_ratio"] = g["prioridad"] / g["minutos"]
            g = g.sort_values("wspt_ratio", ascending=False).reset_index(drop=True)
            g["posicion"]   = range(1, len(g) + 1)
            g["inicio_min"] = g["minutos"].cumsum().shift(1).fillna(0)
            g["fin_min"]    = g["minutos"].cumsum()
            g["ctw"]        = g["fin_min"] * g["prioridad"]
            resultado.append(g)

        return pd.concat(resultado).reset_index(drop=True)


    def run_scenario(
        self,
        nombre:                str            = "escenario",
        cap_factor:            float          = 1.0,
        tipos_excluidos:       Optional[list] = None,
        proveedores_excluidos: Optional[list] = None,
        solo_prioridad_alta:   bool           = False,
    ) -> ScenarioResult:
        """
        Executes a What-If scenario by modifying optimization parameters
        and re-solving the assignment model.

        Args:
            nombre : str
                Name of the scenario.

            cap_factor : float
                Capacity multiplier applied to suppliers.

            tipos_excluidos : list, optional
                Product types removed from the model.

            proveedores_excluidos : list, optional
                Suppliers removed from the model.

            solo_prioridad_alta : bool
                If True, only priority-3 orders are considered.

        Returns:
            ScenarioResult
                Scenario result containing assignments, metrics, and sequencing.
        """
        result = self.optimize(
            cap_factor=cap_factor,
            tipos_excluidos=tipos_excluidos,
            proveedores_excluidos=proveedores_excluidos,
            solo_prioridad_alta=solo_prioridad_alta,
        )
        result.nombre    = nombre
        result.secuencia = self.sequence(result.asignacion)
        return result

    def compare_scenarios(self, scenarios: list[ScenarioResult]) -> pd.DataFrame:
        """
        Compares multiple What-If scenarios and returns a summary table.

        Args:
            scenarios : list[ScenarioResult]
                List of scenario results to compare.

        Returns:
            pd.DataFrame
                Summary table with comparison of multiple scenarios.
        """
        return pd.DataFrame([{
            "Escenario":      s.nombre,
            "Asignadas":      s.metricas["ordenes_asignadas"],
            "Total":          s.metricas["ordenes_totales"],
            "Cobertura (%)":  round(s.metricas["cobertura_pct"], 1),
            "Valor Objetivo": round(s.metricas["valor_objetivo"], 2),
            "Factor Cap":     s.metricas["cap_factor"],
        } for s in scenarios])

    def _check_loaded(self) -> None:
        """
        Checks if data has been loaded.

        Raises:
            RuntimeError: If data has not been loaded.
        """
        if not self._loaded:
            raise RuntimeError("Llama a load_data() antes de continuar.")

    def _check_scored(self) -> None:
        """
        Checks if scores have been built.

        Raises:
            RuntimeError: If scores have not been built.
        """
        if not self._scored:
            raise RuntimeError("Llama a build_scores() antes de optimizar.")

