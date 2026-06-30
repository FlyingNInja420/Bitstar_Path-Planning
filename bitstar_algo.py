import heapq
import math
import random
import time
import cv2
import numpy as np
import matplotlib.pyplot as plt

random.seed(1126)


class Node:
    def __init__(self, state, parent_id=None, g=float("inf"), id=None):
        self.state = state
        self.parent_id = parent_id
        self.g = g
        self.id = id


class BITStar:
    def __init__(
        self,
        xr_state,
        Xgoal_state,
        Xt_def,
        sample_bound,
        rho,
        batch_size,
        max_iter=float("inf"),
        stop_cost=0.0,
        time_limit=float("inf"),
        img=None,
    ):
        self.img = img
        self.xr_state = tuple(xr_state)
        self.Xgoal_state = Xgoal_state
        self.Xt_def = Xt_def
        self.sample_bound = sample_bound
        self.rho = rho
        self.batch_size = batch_size
        self.max_iter = max_iter
        self.stop_cost = stop_cost
        self.time_limit = time_limit

        self.nodes = {}
        self.nextid = 0

        self.qv = []
        self.qe = []

        self.Xncon = {self.Xgoal_state}
        self.Xnew = set()
        self.Xreuse = set()

        self.Vexp_ids = set()
        self.Vrewire_ids = set()
        self.Vsol_ids = set()
        self.csol = float("inf")
        self.best_goal_state_node_id = None

        root_node = Node(state=self.xr_state, parent_id=None, g=0.0, id=self.nextid)
        self.nodes[self.nextid] = root_node
        self.nextid += 1

        root_priority = self.g_hue(root_node.state) + self.h_hue(root_node.state)
        heapq.heappush(self.qv, (root_priority, root_node.id))

        self.sol_hist = []
        self.path = []
        self.start_time = time.time()

    def path_col(self, state1, state2):
        x1, y1 = map(int, state1)
        x2, y2 = map(int, state2)
        num_points = max(abs(x2 - x1), abs(y2 - y1)) + 1
        xs = np.linspace(x1, x2, num_points)
        ys = np.linspace(y1, y2, num_points)
        for x, y in zip(xs, ys):
            xi, yi = int(round(x)), int(round(y))
            if self.in_obs((xi, yi)):
                return True
        return False

    def in_obs(self, state):
        for devx in range(-1, 2):
            for devy in range(-1, 2):
                if (
                    state[0] + devx < 0
                    or state[0] + devx >= self.img.shape[0]
                    or state[1] + devy < 0
                    or state[1] + devy >= self.img.shape[1]
                ):
                    continue
                if self.img[int(state[0] + devx)][int(state[1] + devy)].tolist() == [
                    0,
                    0,
                    0,
                ]:
                    return True
        return False

    def c(self, state1, state2):
        if self.path_col(state1, state2):
            return float("inf")
        dist = self.dist(state1, state2)
        return dist

    def c_hue(self, state1, state2):
        return self.dist(state1, state2)

    def dist(self, state1, state2):
        return math.dist(state1, state2)

    def g_hue(self, state):
        return self.c_hue(self.xr_state, state)

    def h_hue(self, state):
        other_end_state_for_heuristic = self.Xt_def.center
        return self.c_hue(state, other_end_state_for_heuristic)

    def near_rho(self, state, search_set, is_nodes_set=False):
        near_elements = []
        for element in search_set:
            element_state = element.state if is_nodes_set else element
            if self.c_hue(state, element_state) <= self.rho:
                near_elements.append(element)
        return near_elements

    def best_val(self, queue):
        if queue is self.qv:
            if self.qv:
                priority, node_id = self.qv[0]
                return priority
        else:
            if self.qe:
                priority, vb_id, x_id, bl = self.qe[0]
                return priority
        return float("inf")

    def pop_best(self, queue):
        if queue is self.qv:
            if self.qv:
                priority, node_id = heapq.heappop(self.qv)
                return (priority, node_id)
        else:
            if self.qe:
                priority, vb_id, x_id, bl = heapq.heappop(self.qe)
                return (priority, vb_id, x_id, bl)
        return None

    def in_target(self, state):
        return self.Xt_def.in_target(state)

    def sample_free(self, m):
        samples = set()
        num_dim = len(self.sample_bound) // 2
        while len(samples) < m:
            sample_state = tuple(
                random.uniform(
                    self.sample_bound[i * 2],
                    self.sample_bound[i * 2 + 1],
                )
                for i in range(num_dim)
            )
            if not self.in_obs(sample_state):
                samples.add(sample_state)
        return list(samples)

    def sol(self, node_id):
        path = []
        current_id = node_id
        while current_id is not None:
            node = self.nodes[current_id]
            path.append(node.state)
            current_id = node.parent_id
        path.reverse()
        return path

    def visualise_sol(self):
        img_copy = self.img.copy()
        path = self.sol(self.best_goal_state_node_id)
        for i in range(len(path) - 1):
            cv2.line(
                img_copy,
                (int(path[i][1]), int(path[i][0])),
                (int(path[i + 1][1]), int(path[i + 1][0])),
                (255, 0, 0),
                2,
            )
        cv2.imshow("sol Path", img_copy)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        print(f"Solution obtained so far: {path} and its cost: {self.csol:.2f}")
        return path

    def prune(self):
        new_Xreuse = set()
        Xncon_rem = set()
        for x_state in list(self.Xncon):
            if self.g_hue(x_state) + self.h_hue(x_state) >= self.csol:
                Xncon_rem.add(x_state)
        self.Xncon -= Xncon_rem

        V_id_rem = set()
        for v_id in list(self.nodes.keys()):
            if self.nodes.get(v_id).state in self.path:
                continue
            v = self.nodes[v_id]
            if v.g + self.h_hue(v.state) > self.csol:
                V_id_rem.add(v_id)
                if self.g_hue(v.state) + self.h_hue(v.state) < self.csol:
                    new_Xreuse.add(v.state)

        for v_id in V_id_rem:
            if v_id in self.nodes:
                v = self.nodes[v_id]
                del self.nodes[v_id]
                self.Vexp_ids.discard(v_id)
                self.Vrewire_ids.discard(v_id)
                self.Vsol_ids.discard(v_id)

        self.Xreuse = new_Xreuse

    def ExpVertex(self):
        pop_res = self.pop_best(self.qv)
        _, vb_id = pop_res
        vb = self.nodes[vb_id]
        search_set = self.Xncon
        if vb_id in self.Vexp_ids:
            search_set = self.Xnew.intersection(self.Xncon)
        else:
            self.Vexp_ids.add(vb_id)
        Xnear_states = self.near_rho(vb.state, list(search_set), is_nodes_set=False)
        for x_state in Xnear_states:
            hue_pot_cost = vb.g + self.c_hue(vb.state, x_state) + self.h_hue(x_state)
            if hue_pot_cost < self.csol:
                heapq.heappush(self.qe, (hue_pot_cost, vb_id, x_state, True))
        to_rewire = self.csol < float("inf") and vb_id not in self.Vrewire_ids
        if to_rewire:
            self.Vrewire_ids.add(vb_id)
            cont_nodes = [node for node in self.nodes.values() if node.id != vb_id]
            Vnear_nodes = self.near_rho(vb.state, cont_nodes, is_nodes_set=True)
            for w_node in Vnear_nodes:
                g_new = vb.g + self.c_hue(vb.state, w_node.state)
                new_cost = g_new + self.h_hue(w_node.state)
                if g_new < w_node.g and new_cost < self.csol:
                    heapq.heappush(self.qe, (new_cost, vb_id, w_node.id, False))

    def ExpEdge(self):
        pop_res = self.pop_best(self.qe)
        _, vb_id, other_end, is_uncon = pop_res
        vb = self.nodes.get(vb_id)
        xb_state = other_end if is_uncon else self.nodes[other_end].state
        xb_id = other_end if not is_uncon else None
        xb_node = self.nodes.get(xb_id) if not is_uncon else None
        hue_pot_cost = vb.g + self.c_hue(vb.state, xb_state) + self.h_hue(xb_state)
        if hue_pot_cost >= self.csol:
            self.qv = []
            self.qe = []
            return
        edge_cost = self.c(vb.state, xb_state)
        if edge_cost == float("inf"):
            return
        g_new = vb.g + edge_cost
        if is_uncon:
            if xb_state in self.Xncon:
                if g_new + self.h_hue(xb_state) < self.csol:
                    self.Xncon.discard(xb_state)
                    new_node = Node(
                        state=xb_state,
                        parent_id=vb_id,
                        g=g_new,
                        id=self.nextid,
                    )
                    self.nodes[new_node.id] = new_node
                    self.nextid += 1
                    heapq.heappush(
                        self.qv, (new_node.g + self.h_hue(new_node.state), new_node.id)
                    )
                    if self.in_target(xb_state) and new_node.g < self.csol:
                        self.Vsol_ids.add(new_node.id)
                        self.csol = new_node.g
                        self.best_goal_state_node_id = new_node.id
                        pause_start = time.time()
                        self.path = self.visualise_sol()
                        pause_end = time.time()
                        self.start_time += pause_end - pause_start
                        self.sol_hist.append((self.csol, time.time() - self.start_time))
        else:
            xb_node = self.nodes[xb_id]
            if g_new < xb_node.g and g_new + self.h_hue(xb_node.state) < self.csol:
                xb_node.parent_id = vb_id
                xb_node.g = g_new
                if xb_id in self.Vsol_ids:
                    prev = self.csol
                    self.csol = xb_node.g
                    self.best_goal_state_node_id = xb_node.id
                    if prev > self.csol + 2:
                        pause_start = time.time()
                        self.path = self.visualise_sol()
                        pause_end = time.time()
                        self.start_time += pause_end - pause_start
                        self.sol_hist.append((self.csol, time.time() - self.start_time))
                self.Vexp_ids.discard(xb_node.id)

    def plan(self):
        iteration = 0
        self.start_time = time.time()
        print("Starting BIT* planning...")
        stop = False
        while not stop:
            iteration += 1
            elapsed_time = time.time() - self.start_time
            best_qv_value = self.best_val(self.qv)
            best_qe_value = self.best_val(self.qe)

            if best_qv_value == float("inf") and best_qe_value == float("inf"):
                self.prune()
                self.Xnew = set(self.sample_free(self.batch_size))
                self.Xncon.update(self.Xnew)
                self.Xncon.update(self.Xreuse)
                self.Xreuse = set()
                self.qv = []
                self.Vexp_ids = set()
                self.Vrewire_ids = set()
                for node_id, node in self.nodes.items():
                    priority = node.g + self.h_hue(node.state)
                    heapq.heappush(self.qv, (priority, node_id))
            elif best_qv_value <= best_qe_value:
                self.ExpVertex()
            else:
                self.ExpEdge()

            elapsed_time = time.time() - self.start_time
            if iteration >= self.max_iter:
                stop = True
                print(f"Stopping due to reaching maximum iterations ({self.max_iter}).")
            if self.csol <= self.stop_cost:
                stop = True
                print(
                    f"Stopping due to sol cost reaching {self.csol:.2f} (<= {self.stop_cost})."
                )
            if elapsed_time >= self.time_limit:
                stop = True
                print(f"Stopping due to time limit ({self.time_limit:.2f}s).")

        print(
            f"\nPlanning finished after {iteration} iterations ({elapsed_time:.2f}s)."
        )

        if self.best_goal_state_node_id is not None:
            print(
                f"Retrieving best sol path for node ID: {self.best_goal_state_node_id} with cost {self.csol:.2f}."
            )
            print(f"Solution history {self.sol_hist}")
            print(f"Final sol cost: {planner.csol:.2f}")
            costs, times = zip(*planner.sol_hist)
            plt.figure()
            plt.plot(times, costs, marker="o")
            plt.title("Solution Cost Reduction Over Time")
            plt.xlabel("Time (s)")
            plt.ylabel("Solution Cost")
            plt.grid(True)
            plt.show()

            # # To save the path to a text file, uncomment the following lines:
            # with open("final_path.txt", "w") as f:
            #     f.write("Final path:\n")
            #     f.write("State coordinates (row, column):\n")
            #     f.write(f"Final sol cost: {planner.csol:.2f}\n")
            #     for state in self.path:
            #         f.write(f"{state[0]}, {state[1]}\n")
            # print("Final path saved to final_path.txt")

            return self.visualise_sol()

        else:
            print("No sol found within the given constraints.")
            return None


if __name__ == "__main__":
    img = cv2.imread("Image2.png")
    green_max_j = green_max_i = -1
    green_min_i = green_min_j = 600
    red_max_j = red_max_i = -1
    red_min_i = red_min_j = 600
    for i in range(600):
        for j in range(600):
            if (76, 177, 34) == (img[i][j][0], img[i][j][1], img[i][j][2]):
                green_max_i = max(green_max_i, i)
                green_max_j = max(green_max_j, j)
                green_min_i = min(green_min_i, i)
                green_min_j = min(green_min_j, j)
            if (36, 28, 237) == (img[i][j][0], img[i][j][1], img[i][j][2]):
                red_max_i = max(red_max_i, i)
                red_max_j = max(red_max_j, j)
                red_min_i = min(red_min_i, i)
                red_min_j = min(red_min_j, j)

    start_state = ((green_max_i + green_min_i) // 2, (green_max_j + green_min_j) // 2)
    other_end_centre = ((red_max_i + red_min_i) // 2, (red_max_j + red_min_j) // 2)
    other_end_radius = (green_max_i - green_min_i) // 2

    class Target_set:
        def __init__(self, center, radius):
            self.center = center
            self.radius = radius

        def in_target(self, state):
            return math.dist(state, self.center) <= self.radius

    target_set = Target_set(other_end_centre, other_end_radius)
    goal_state = other_end_centre
    sample_bound = (0, 599, 0, 599)
    rho = 100
    batch_size = 25
    max_iter = 10000
    time_limit = 60.0
    stop_cost = 0.0
    print("Setting up BIT* planner...")
    planner = BITStar(
        start_state,
        goal_state,
        target_set,
        sample_bound,
        rho,
        batch_size,
        max_iter,
        stop_cost,
        time_limit,
        img,
    )
    sol_path = planner.plan()
    if sol_path:
        print(f"\nFinal sol cost: {planner.csol:.2f}")
    else:
        print("\nFailed to find a sol within the given constraints.")
    print(start_state, target_set.center)
