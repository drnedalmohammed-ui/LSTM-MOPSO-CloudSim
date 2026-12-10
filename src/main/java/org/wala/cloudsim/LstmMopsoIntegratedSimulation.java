package org.wala.cloudsim;

import org.cloudsimplus.allocationpolicies.VmAllocationPolicySimple;
import org.cloudsimplus.brokers.DatacenterBrokerSimple;
import org.cloudsimplus.cloudlets.Cloudlet;
import org.cloudsimplus.cloudlets.CloudletExecution;
import org.cloudsimplus.cloudlets.CloudletSimple;
import org.cloudsimplus.core.CloudSimEntity;
import org.cloudsimplus.core.CloudSimPlus;
import org.cloudsimplus.core.events.SimEvent;
import org.cloudsimplus.datacenters.DatacenterSimple;
import org.cloudsimplus.hosts.HostSimple;
import org.cloudsimplus.resources.Pe;
import org.cloudsimplus.resources.PeSimple;
import org.cloudsimplus.schedulers.cloudlet.CloudletSchedulerSpaceShared;
import org.cloudsimplus.schedulers.vm.VmSchedulerTimeShared;
import org.cloudsimplus.utilizationmodels.UtilizationModelFull;
import org.cloudsimplus.vms.Vm;
import org.cloudsimplus.vms.VmSimple;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.Set;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

/**
 * Event-driven CloudSim Plus experiment integrating an LSTM workload forecast
 * with a discrete MOPSO batch scheduler.
 *
 * Policies:
 * baseline   : greedy online placement, pressure fixed to 1
 * lstm_only  : greedy online placement, LSTM-derived pressure
 * mopso_only : discrete MOPSO, pressure fixed to 1
 * integrated : discrete MOPSO, LSTM-derived pressure
 *
 * The optimizer models the two PE queues of each VM. It optimizes only tasks
 * that have actually arrived in the current arrival batch. Forecasts affect
 * the queue-wait objective; no synthetic/future Cloudlets are created.
 */
public final class LstmMopsoIntegratedSimulation {
    private static final Path INPUT =
            Paths.get("python_model", "fair_forecast_comparison.csv");
    private static final Path RESULTS = Paths.get("results");
    private static final double ALPHA = 0.5;
    private static final double TRAINING_MEAN_WORKLOAD = 109.0339;
    private static final double[] VM_MIPS = {1000.0, 1500.0};
    private static final int ARRIVAL_EVENT = 1001;
    private static final double EPS = 1e-8;

    private LstmMopsoIntegratedSimulation() {}

    private static final class Period {
        final int timeIndex;
        final double actual, last, ridge, lstm;

        Period(String[] c) {
            timeIndex = Integer.parseInt(c[0].trim());
            actual = Double.parseDouble(c[1].trim());
            last = Double.parseDouble(c[2].trim());
            ridge = Double.parseDouble(c[3].trim());
            lstm = Double.parseDouble(c[4].trim());
        }
    }

    private static final class TaskRecord {
        final Cloudlet cloudlet;
        final int taskId, timeIndex;
        final double arrival, actual, prediction;
        final long length;
        int assignedVm = -1, predictedPe = -1;
        double dispatchTime = -1, estimatedQueueWait, estimatedStart, estimatedFinish;

        TaskRecord(Cloudlet cloudlet, int taskId, int timeIndex, double arrival,
                   double actual, double prediction, long length) {
            this.cloudlet = cloudlet;
            this.taskId = taskId;
            this.timeIndex = timeIndex;
            this.arrival = arrival;
            this.actual = actual;
            this.prediction = prediction;
            this.length = length;
        }
    }

    private static final class Plan {
        final int[] vm, pe;
        final double[] start, finish, wait;
        final double objective1, objective2;

        Plan(int[] vm, int[] pe, double[] start, double[] finish, double[] wait,
             double objective1, double objective2) {
            this.vm = vm.clone();
            this.pe = pe.clone();
            this.start = start.clone();
            this.finish = finish.clone();
            this.wait = wait.clone();
            this.objective1 = objective1;
            this.objective2 = objective2;
        }
    }

    private static final class Particle {
        int[] position, personalBest;
        double[] velocity;
        Plan personalBestPlan;

        Particle(int tasks) {
            position = new int[tasks];
            personalBest = new int[tasks];
            velocity = new double[tasks];
        }
    }

    /** Discrete MOPSO using the current two-PE readiness state of CloudSim VMs. */
    private static final class BatchMopso {
        private static final int PARTICLES = 30, ITERATIONS = 100, ARCHIVE_LIMIT = 50;
        private static final double W_MAX = 0.90, W_MIN = 0.40;
        private static final double C1 = 1.70, C2 = 1.70, VMAX = 4.0, MUTATION = 0.25;
        private final Random random;

        BatchMopso(long seed) { random = new Random(seed); }

        Plan optimize(List<TaskRecord> batch, double[][] initialReady, double pressure) {
            int n = batch.size();
            double[] arrivals = new double[n];
            long[] lengths = new long[n];
            for (int i = 0; i < n; i++) {
                arrivals[i] = batch.get(i).arrival;
                lengths[i] = batch.get(i).length;
            }

            List<Particle> swarm = new ArrayList<>();
            List<Plan> archive = new ArrayList<>();

            for (int p = 0; p < PARTICLES; p++) {
                Particle particle = new Particle(n);
                for (int t = 0; t < n; t++) {
                    particle.position[t] = random.nextInt(VM_MIPS.length);
                    particle.velocity[t] = random.nextDouble() * 2.0 - 1.0;
                }
                particle.personalBest = particle.position.clone();
                particle.personalBestPlan = evaluate(particle.position, arrivals, lengths,
                        initialReady, pressure);
                swarm.add(particle);
                updateArchive(archive, particle.personalBestPlan);
            }

            for (int iteration = 0; iteration < ITERATIONS; iteration++) {
                double inertia = W_MAX - (W_MAX - W_MIN) *
                        iteration / Math.max(1.0, ITERATIONS - 1.0);
                for (Particle particle : swarm) {
                    Plan leader = selectLeader(archive);
                    for (int t = 0; t < n; t++) {
                        double r1 = random.nextDouble(), r2 = random.nextDouble();
                        double cognitive = particle.personalBest[t] == particle.position[t]
                                ? 0.0 : C1 * r1;
                        double social = leader.vm[t] == particle.position[t]
                                ? 0.0 : C2 * r2;
                        particle.velocity[t] = inertia * particle.velocity[t]
                                + cognitive + social;
                        particle.velocity[t] = Math.max(-VMAX,
                                Math.min(VMAX, particle.velocity[t]));
                        double probability = 1.0 / (1.0 + Math.exp(-Math.abs(particle.velocity[t])));
                        if (random.nextDouble() < probability) {
                            int target = random.nextBoolean()
                                    ? leader.vm[t] : particle.personalBest[t];
                            if (target != particle.position[t]) particle.position[t] = target;
                        }
                        if (random.nextDouble() < MUTATION) {
                            particle.position[t] = random.nextInt(VM_MIPS.length);
                        }
                    }

                    Plan current = evaluate(particle.position, arrivals, lengths,
                            initialReady, pressure);
                    if (dominates(current, particle.personalBestPlan)) {
                        particle.personalBest = particle.position.clone();
                        particle.personalBestPlan = current;
                    } else if (!dominates(particle.personalBestPlan, current)
                            && random.nextBoolean()) {
                        particle.personalBest = particle.position.clone();
                        particle.personalBestPlan = current;
                    }
                    updateArchive(archive, current);
                }
            }
            if (archive.isEmpty()) throw new IllegalStateException("MOPSO archive is empty.");
            return selectCompromise(archive);
        }

        private static Plan evaluate(int[] assignment, double[] arrivals, long[] lengths,
                                     double[][] initialReady, double pressure) {
            double[][] ready = {initialReady[0].clone(), initialReady[1].clone()};
            int n = assignment.length;
            int[] vmChoice = new int[n], peChoice = new int[n];
            double[] starts = new double[n], finishes = new double[n], waits = new double[n];
            double totalResponse = 0, totalWait = 0, makespan = 0;

            for (int t = 0; t < n; t++) {
                int vm = assignment[t];
                int pe = ready[vm][0] <= ready[vm][1] ? 0 : 1;
                double start = Math.max(arrivals[t], ready[vm][pe]);
                double wait = Math.max(0, start - arrivals[t]);
                double finish = start + lengths[t] / VM_MIPS[vm];
                ready[vm][pe] = finish;
                vmChoice[t] = vm; peChoice[t] = pe;
                starts[t] = start; waits[t] = wait; finishes[t] = finish;
                totalResponse += finish - arrivals[t];
                totalWait += wait;
                makespan = Math.max(makespan, finish);
            }
            double adjustedMeanResponse = totalResponse / n
                    + ALPHA * pressure * totalWait / n;
            return new Plan(vmChoice, peChoice, starts, finishes, waits,
                    adjustedMeanResponse, makespan);
        }

        private static boolean dominates(Plan a, Plan b) {
            boolean noWorse = a.objective1 <= b.objective1 && a.objective2 <= b.objective2;
            boolean better = a.objective1 < b.objective1 || a.objective2 < b.objective2;
            return noWorse && better;
        }

        private static void updateArchive(List<Plan> archive, Plan candidate) {
            for (Plan old : archive) {
                if ((Math.abs(old.objective1 - candidate.objective1) <= 1e-9
                        && Math.abs(old.objective2 - candidate.objective2) <= 1e-9)
                        || dominates(old, candidate)) return;
            }
            archive.removeIf(old -> dominates(candidate, old));
            archive.add(candidate);
            if (archive.size() > ARCHIVE_LIMIT) {
                double[] crowd = crowding(archive);
                int remove = -1;
                double min = Double.POSITIVE_INFINITY;
                for (int i = 0; i < crowd.length; i++) {
                    if (crowd[i] < min) { min = crowd[i]; remove = i; }
                }
                if (remove >= 0) archive.remove(remove);
            }
        }

        private Plan selectLeader(List<Plan> archive) {
            if (archive.size() == 1) return archive.get(0);
            double[] d = crowding(archive);
            int a = random.nextInt(archive.size());
            int b = random.nextInt(archive.size() - 1);
            if (b >= a) b++;
            if (d[a] > d[b]) return archive.get(a);
            if (d[b] > d[a]) return archive.get(b);
            return archive.get(random.nextBoolean() ? a : b);
        }

        private static double[] crowding(List<Plan> plans) {
            int n = plans.size();
            double[] d = new double[n];
            if (n <= 2) { Arrays.fill(d, Double.POSITIVE_INFINITY); return d; }
            for (int objective = 0; objective < 2; objective++) {
                final int obj = objective;
                List<Integer> order = new ArrayList<>();
                for (int i = 0; i < n; i++) order.add(i);
                order.sort(Comparator.comparingDouble(i ->
                        obj == 0 ? plans.get(i).objective1 : plans.get(i).objective2));
                double min = value(plans.get(order.get(0)), obj);
                double max = value(plans.get(order.get(n - 1)), obj);
                d[order.get(0)] = Double.POSITIVE_INFINITY;
                d[order.get(n - 1)] = Double.POSITIVE_INFINITY;
                if (max - min <= 1e-12) continue;
                for (int k = 1; k < n - 1; k++) {
                    int i = order.get(k);
                    if (!Double.isInfinite(d[i])) {
                        d[i] += (value(plans.get(order.get(k + 1)), obj)
                                - value(plans.get(order.get(k - 1)), obj)) / (max - min);
                    }
                }
            }
            return d;
        }

        private static double value(Plan p, int objective) {
            return objective == 0 ? p.objective1 : p.objective2;
        }

        /** Select a normalized-distance knee compromise from the Pareto archive. */
        private static Plan selectCompromise(List<Plan> archive) {
            double min1 = archive.stream().mapToDouble(p -> p.objective1).min().orElseThrow();
            double max1 = archive.stream().mapToDouble(p -> p.objective1).max().orElseThrow();
            double min2 = archive.stream().mapToDouble(p -> p.objective2).min().orElseThrow();
            double max2 = archive.stream().mapToDouble(p -> p.objective2).max().orElseThrow();
            Plan best = null;
            double bestDistance = Double.POSITIVE_INFINITY;
            for (Plan p : archive) {
                double x = max1 - min1 <= 1e-12 ? 0 : (p.objective1 - min1) / (max1 - min1);
                double y = max2 - min2 <= 1e-12 ? 0 : (p.objective2 - min2) / (max2 - min2);
                double distance = Math.hypot(x, y);
                if (distance < bestDistance) { bestDistance = distance; best = p; }
            }
            return best;
        }
    }

    private static final class ArrivalDispatcher extends CloudSimEntity {
        private final DatacenterBrokerSimple broker;
        private final List<Vm> vms;
        private final List<TaskRecord> records;
        private final String policy;
        private final int seed;

        ArrivalDispatcher(CloudSimPlus simulation, DatacenterBrokerSimple broker,
                          List<Vm> vms, List<TaskRecord> records, String policy, int seed) {
            super(simulation);
            this.broker = broker;
            this.vms = vms;
            this.records = records;
            this.policy = policy;
            this.seed = seed;
        }

        @Override protected void startInternal() {
            for (TaskRecord r : records) schedule(r.arrival, ARRIVAL_EVENT, r);
        }

        @Override
public void processEvent(SimEvent event) {
    if (event.getTag() != ARRIVAL_EVENT) return;

    TaskRecord trigger = (TaskRecord) event.getData();

    if (broker.getVmCreatedList().size() < vms.size()) {
        schedule(0.01, ARRIVAL_EVENT, trigger);
        return;
    }

    double now = getSimulation().clock();

    List<TaskRecord> batch = new ArrayList<>();

    for (TaskRecord r : records) {
        if (r.dispatchTime < 0 && r.arrival <= now + EPS) {
            batch.add(r);
        }
    }

    if (batch.isEmpty()) return;

    batch.sort(Comparator.comparingInt(r -> r.taskId));

    double pressure = pressureFor(policy, trigger.prediction);
    double[][] ready = currentReadiness(now, vms, records, broker);

    boolean useMopso =
            policy.equals("mopso_only") || policy.equals("integrated");

    Plan plan;

    if (useMopso) {
        plan = new BatchMopso(
                seed + 1009L * trigger.timeIndex + trigger.taskId
        ).optimize(batch, ready, pressure);
    } else {
        plan = greedyPlan(batch, ready, pressure);
    }

    // Submit planned Cloudlets.
    for (int i = 0; i < batch.size(); i++) {

        TaskRecord r = batch.get(i);
        int vmId = plan.vm[i];

        r.dispatchTime = now;
        r.assignedVm = vmId;
        r.predictedPe = plan.pe[i];
        r.estimatedStart = plan.start[i];
        r.estimatedFinish = plan.finish[i];
        r.estimatedQueueWait = plan.wait[i];

        r.cloudlet.setSubmissionDelay(0);
        r.cloudlet.setVm(vms.get(vmId));

        broker.submitCloudlet(r.cloudlet);
    }
}
    }
    private static double pressureFor(String policy, double prediction) {
        if (policy.equals("baseline") || policy.equals("mopso_only")) return 1.0;
        return Math.max(0.1, prediction / TRAINING_MEAN_WORKLOAD);
    }

    private static Plan greedyPlan(List<TaskRecord> batch, double[][] initialReady,
                                   double pressure) {
        double[][] ready = {initialReady[0].clone(), initialReady[1].clone()};
        int n = batch.size();
        int[] vm = new int[n], pe = new int[n];
        double[] start = new double[n], finish = new double[n], wait = new double[n];
        double sumResponse = 0, sumWait = 0, makespan = 0;

        for (int i = 0; i < n; i++) {
            TaskRecord r = batch.get(i);
            double best = Double.POSITIVE_INFINITY;
            for (int v = 0; v < vmsCount(); v++) {
                for (int p = 0; p < 2; p++) {
                    double s = Math.max(r.arrival, ready[v][p]);
                    double q = Math.max(0, s - r.arrival);
                    double f = s + r.length / VM_MIPS[v];
                    double score = f + ALPHA * pressure * q;
                    if (score < best) {
                        best = score; vm[i] = v; pe[i] = p;
                        start[i] = s; wait[i] = q; finish[i] = f;
                    }
                }
            }
            ready[vm[i]][pe[i]] = finish[i];
            sumResponse += finish[i] - r.arrival;
            sumWait += wait[i];
            makespan = Math.max(makespan, finish[i]);
        }
        return new Plan(vm, pe, start, finish, wait,
                sumResponse / n + ALPHA * pressure * sumWait / n, makespan);
    }

    private static int vmsCount() { return VM_MIPS.length; }

   
/** Reconstruct two-PE readiness while preserving CloudSim submission behavior. */
private static double[][] currentReadiness(
    double now,
    List<Vm> vms,
    List<TaskRecord> records,
    DatacenterBrokerSimple broker) {

    double[][] ready = {
        {now, now},
        {now, now}
    };

    for (int v = 0; v < vms.size(); v++) {
        Vm vm = vms.get(v);
        var scheduler = vm.getCloudletScheduler();

        Set<Cloudlet> known = new HashSet<>();
        boolean[] occupied = {false, false};

        // 1. Account for cloudlets currently executing.
        for (CloudletExecution execution : scheduler.getCloudletExecList()) {
            Cloudlet c = execution.getCloudlet();
            known.add(c);

            int pe = ready[v][0] <= ready[v][1] ? 0 : 1;

            double remaining = Math.max(
                0.0, execution.getRemainingCloudletLength()
            );

            double allocatedMips = execution.getLastAllocatedMips();

            double rate =
                allocatedMips > 0 && Double.isFinite(allocatedMips)
                    ? allocatedMips
                    : VM_MIPS[v];

            ready[v][pe] = Math.max(
                now,
                ready[v][pe] + remaining / rate
            );

            occupied[pe] = true;
        }

        // 2. Preserve the existing waiting-list order.
        // Waiting cloudlets must follow occupied PEs, not free PEs.
        for (CloudletExecution execution : scheduler.getCloudletWaitingList()) {
            Cloudlet c = execution.getCloudlet();
            known.add(c);

            if (c.getStatus() == Cloudlet.Status.FROZEN) {
                continue;
            }

            int pe;

            if (occupied[0] && occupied[1]) {
                pe = ready[v][0] <= ready[v][1] ? 0 : 1;
            } else if (occupied[0]) {
              pe = 1;
            } else if (occupied[1]) {
              pe = 0;
            } else {
                // Defensive fallback for an unusual scheduler state.
                pe = ready[v][0] <= ready[v][1] ? 0 : 1;
            }

            double remaining = Math.max(
                0.0, execution.getRemainingCloudletLength()
            );

            ready[v][pe] += remaining / VM_MIPS[v];
            occupied[pe] = true;
        }

        // 3. Account for submitted cloudlets not yet visible
        // in the VM scheduler. They follow submission behavior:
        // use a free PE immediately, otherwise wait for the earliest PE.
        List<TaskRecord> pending = new ArrayList<>();

        for (TaskRecord r : records) {
            if (r.assignedVm == v
                    && r.dispatchTime >= 0
                    && !known.contains(r.cloudlet)
                    && !isTerminal(r.cloudlet, broker)) {
                pending.add(r);
            }
        }

        pending.sort(
            Comparator.comparingDouble((TaskRecord r) -> r.dispatchTime)
                .thenComparingInt(r -> r.taskId)
        );
        for (TaskRecord r : pending) {
            int pe = ready[v][0] <= ready[v][1] ? 0 : 1;

            ready[v][pe] = Math.max(now, ready[v][pe])
                + r.length / VM_MIPS[v];

            occupied[pe] = true;
            known.add(r.cloudlet);
        }
    }

    return ready;
}

    private static boolean isTerminal(Cloudlet c, DatacenterBrokerSimple broker) {
        Cloudlet.Status s = c.getStatus();
        return s == Cloudlet.Status.SUCCESS || s == Cloudlet.Status.FAILED
                || s == Cloudlet.Status.CANCELED
                || s == Cloudlet.Status.FAILED_RESOURCE_UNAVAILABLE
                || broker.getCloudletFinishedList().contains(c);
    }

    private static List<Period> readPeriods() throws IOException {
        List<String> lines = Files.readAllLines(INPUT, StandardCharsets.UTF_8);
        if (lines.size() < 2) throw new IllegalArgumentException("Input CSV has no data rows.");
        List<Period> periods = new ArrayList<>();
        for (int i = 1; i < lines.size(); i++) {
            if (lines.get(i).trim().isEmpty()) continue;
            String[] c = lines.get(i).split(",", -1);
            if (c.length < 5) throw new IllegalArgumentException("Invalid CSV row: " + (i + 1));
            periods.add(new Period(c));
        }
        if (periods.size() != 200) {
            throw new IllegalArgumentException("Expected 200 data rows, found " + periods.size());
        }
        for (int i = 0; i < periods.size(); i++) {
            int expectedIndex = 800 + i;
            if (periods.get(i).timeIndex != expectedIndex) {
                throw new IllegalArgumentException("Expected TimeIndex " + expectedIndex + ", found " + periods.get(i).timeIndex);
            }
        }
        return periods;
    }

    private static int tasksPerPeriod(double workload) {
        return Math.max(1, (int) Math.round(workload / 25.0));
    }

    private static long taskLength(int taskId) {
        return 2000L + (taskId % 8) * 3000L;
    }

    private static void run(String policy, int seed) throws Exception {
        List<Period> periods = readPeriods();
        Random arrivalRandom = new Random(seed);
        CloudSimPlus simulation = new CloudSimPlus();

        List<Pe> peList = new ArrayList<>();
        for (int i = 0; i < 4; i++) peList.add(new PeSimple(1500));
        HostSimple host = new HostSimple(16384, 100000, 1000000, peList);
        host.setVmScheduler(new VmSchedulerTimeShared());
        new DatacenterSimple(simulation, Collections.singletonList(host),
                new VmAllocationPolicySimple());
        DatacenterBrokerSimple broker = new DatacenterBrokerSimple(simulation);

        List<Vm> vms = new ArrayList<>();
        for (int i = 0; i < 2; i++) {
            VmSimple vm = new VmSimple(VM_MIPS[i], 2);
            vm.setRam(4096).setBw(10000).setSize(100000)
                    .setCloudletScheduler(new CloudletSchedulerSpaceShared());
            vms.add(vm);
        }
        broker.submitVmList(vms);

        List<TaskRecord> records = new ArrayList<>();
        int taskId = 0;
        for (int p = 0; p < periods.size(); p++) {
            Period period = periods.get(p);
            double arrival = p + arrivalRandom.nextDouble() * 0.5;
            double prediction = period.lstm;
            int count = tasksPerPeriod(period.actual);
            for (int j = 0; j < count; j++) {
                long length = taskLength(taskId);
                CloudletSimple cloudlet = new CloudletSimple(length, 1);
                cloudlet.setFileSize(300);
                cloudlet.setOutputSize(300);
                cloudlet.setUtilizationModelCpu(new UtilizationModelFull());
                records.add(new TaskRecord(cloudlet, taskId, period.timeIndex,
                        arrival, period.actual, prediction, length));
                taskId++;
            }
        }

        new ArrivalDispatcher(simulation, broker, vms, records, policy, seed);
        simulation.start();

        if (broker.getCloudletFinishedList().size() != records.size()) {
            long unfinished = records.stream()
                    .filter(r -> !broker.getCloudletFinishedList().contains(r.cloudlet)).count();
            throw new IllegalStateException("Not all Cloudlets finished: "
                    + broker.getCloudletFinishedList().size() + "/" + records.size()
                    + "; unfinished=" + unfinished);
        }

        Files.createDirectories(RESULTS);
      Path output = RESULTS.resolve("lstm_mopso_integrated_repro_"
                + policy + "_scenario" + seed + ".csv");
        List<String> lines = new ArrayList<>();
        lines.add("TaskID,TimeIndex,ArrivalTime,ActualWorkload,Prediction,TaskLength,VMID,"
                + "StartTime,FinishTime,ResponseTime,Status,PredictedPE,EstimatedQueueWait,"
                + "EstimatedStart,EstimatedFinish,ObservedStartMinusArrival,StartError,FinishError,ActualWorkloadWait,ActualDcQueueWait");
        records.sort(Comparator.comparingInt(r -> r.taskId));
        double totalResponse = 0, makespan = 0;
        for (TaskRecord r : records) {
            Cloudlet c = r.cloudlet;
            double start = c.getStartTime(), finish = c.getFinishTime();
            double response = finish - r.arrival;
            totalResponse += response;
            makespan = Math.max(makespan, finish);
            lines.add(String.format(Locale.US,
                    "%d,%d,%.4f,%.4f,%.4f,%d,%d,%.4f,%.4f,%.4f,%s,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f",
                    r.taskId, r.timeIndex, r.arrival, r.actual, r.prediction, r.length,
                    c.getVm().getId(), start, finish, response, c.getStatus(), r.predictedPe,
                    r.estimatedQueueWait, r.estimatedStart, r.estimatedFinish,
                    start - r.arrival, r.estimatedStart - start,
r.estimatedFinish - finish, Math.max(0, start - r.arrival),
c.getStartWaitTime()));
        }
        Files.write(output, lines, StandardCharsets.UTF_8, StandardOpenOption.CREATE_NEW);
        System.out.println("Policy: " + policy);
        System.out.println("Seed: " + seed);
        System.out.println("Tasks: " + records.size());
        System.out.println("Finished: " + broker.getCloudletFinishedList().size());
        System.out.println("Average response time: " + totalResponse / records.size());
        System.out.println("Makespan: " + makespan);
        System.out.println("CSV saved: " + output.toAbsolutePath());
    }

    public static void main(String[] args) throws Exception {
        String policy = args.length > 0 ? args[0].toLowerCase(Locale.ROOT) : "integrated";
        int seed = args.length > 1 ? Integer.parseInt(args[1]) : 43;
        if (!Arrays.asList("baseline", "lstm_only", "mopso_only", "integrated").contains(policy)) {
            throw new IllegalArgumentException(
                    "Policy must be baseline, lstm_only, mopso_only, or integrated.");
        }
        run(policy, seed);
    }
}

