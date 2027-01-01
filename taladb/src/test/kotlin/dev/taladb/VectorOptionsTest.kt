package dev.taladb

import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import kotlin.math.cos
import kotlin.math.sin

/**
 * Option validation, wire encoding and result decoding for vector search, plus
 * the batched-build calls [VectorTest] only reaches through `rebuildVectorIndex`.
 */
class VectorOptionsTest {
    @get:Rule val tmp = TemporaryFolder()

    private lateinit var db: TalaDB
    private lateinit var docs: TalaCollection<Doc>

    @Before
    fun seed(): Unit =
        runBlocking {
            db = TalaDB.open(tmp.root.resolve("options.db"))
            docs = db.collection<Doc>("docs")
            docs.createVectorIndex("embedding", dimensions = 2)
            docs.insertMany(
                (0 until 20).map { i ->
                    val angle = i * Math.PI / 10
                    Doc(title = "d$i", kind = if (i % 2 == 0) "a" else "b", embedding = listOf(cos(angle).toFloat(), sin(angle).toFloat()))
                },
            )
        }

    @After
    fun close() = db.close()

    // -- VectorQueryOptions: no engine needed ---------------------------------

    @Test
    fun eachInvalidQueryOptionIsRefused() {
        assertThrows(IllegalArgumentException::class.java) { VectorQueryOptions(efSearch = 0) }
        assertThrows(IllegalArgumentException::class.java) { VectorQueryOptions(scoreThreshold = Float.NaN) }
        assertThrows(IllegalArgumentException::class.java) { VectorQueryOptions(scoreThreshold = Float.POSITIVE_INFINITY) }
        assertThrows(IllegalArgumentException::class.java) { VectorQueryOptions(offset = -1) }
        assertThrows(IllegalArgumentException::class.java) { VectorQueryOptions(groupSize = 0) }
        assertThrows(IllegalArgumentException::class.java) { VectorQueryOptions(oversampling = 0) }
        assertThrows(IllegalArgumentException::class.java) { VectorQueryOptions(oversampling = 101) }
    }

    @Test
    fun boundaryQueryOptionsAreAccepted() {
        VectorQueryOptions(efSearch = 1, offset = 0, groupSize = 1, oversampling = 1)
        VectorQueryOptions(oversampling = 100, scoreThreshold = -1f)
    }

    @Test
    fun defaultQueryOptionsSendOnlyTheMode() {
        assertEquals(buildJsonObject { put("mode", "auto") }, VectorQueryOptions().toJson())
    }

    @Test
    fun everyQueryOptionSerialisesToTheEnginesKey() {
        val json =
            VectorQueryOptions(
                mode = VectorSearchMode.Ann,
                efSearch = 64,
                scoreThreshold = 0.5f,
                offset = 10,
                groupBy = "kind",
                groupSize = 2,
                oversampling = 8,
            ).toJson()
        assertEquals(JsonPrimitive("ann"), json["mode"])
        assertEquals(JsonPrimitive(64), json["efSearch"])
        assertEquals(JsonPrimitive(0.5f), json["scoreThreshold"])
        assertEquals(JsonPrimitive(10), json["offset"])
        assertEquals(JsonPrimitive("kind"), json["groupBy"])
        assertEquals(JsonPrimitive(2), json["groupSize"])
        assertEquals(JsonPrimitive(8), json["oversampling"])
    }

    @Test
    fun searchModesUseTheirWireNames() {
        assertEquals(
            listOf("auto", "exact", "ann"),
            VectorSearchMode.entries.map { it.wire },
        )
    }

    // -- Decoding what the engine reports ------------------------------------

    @Test
    fun indexStatusDecodesEveryState() {
        val states =
            mapOf(
                "flat" to VectorIndexState.Flat,
                "ready" to VectorIndexState.Ready,
                "stale" to VectorIndexState.Stale,
                "rebuildRequired" to VectorIndexState.RebuildRequired,
            )
        for ((wire, expected) in states) {
            val status =
                TalaJson.decodeFromString(
                    VectorIndexStatus.serializer(),
                    """{"field":"embedding","state":"$wire","persistent":true,"indexedVectors":3,"totalVectors":5,"deletedNodes":1,"revision":7}""",
                )
            assertEquals(expected, status.state)
            assertEquals(3L, status.indexedVectors)
            assertEquals(5L, status.totalVectors)
            assertNull(status.indexRevision)
            assertNull(status.options)
            assertNull(status.build)
        }
    }

    @Test
    fun buildProgressDecodesEveryStateAndAnError() {
        val states =
            mapOf(
                "building" to VectorBuildState.Building,
                "ready" to VectorBuildState.Ready,
                "cancelled" to VectorBuildState.Cancelled,
                "failed" to VectorBuildState.Failed,
            )
        for ((wire, expected) in states) {
            val progress =
                TalaJson.decodeFromString(
                    VectorBuildProgress.serializer(),
                    """{"id":"b1","state":"$wire","processed":2,"total":9,"revision":4,"error":"out of memory"}""",
                )
            assertEquals(expected, progress.state)
            assertEquals("out of memory", progress.error)
        }
    }

    @Test
    fun executionAndRecallDecode() {
        val execution =
            TalaJson.decodeFromString(
                VectorExecution.serializer(),
                """{"path":"hnsw","reason":"graphReady","revision":3,"efSearch":40,"distanceComputations":123}""",
            )
        assertEquals("hnsw", execution.path)
        assertEquals(40, execution.efSearch)
        assertEquals(123L, execution.distanceComputations)

        val recall =
            TalaJson.decodeFromString(
                VectorRecall.serializer(),
                """{"recallAtK":0.75,"queries":2,"topK":5,"exactMs":1.5,"annMs":0.5}""",
            )
        assertEquals(0.75, recall.recallAtK, 0.0)
        assertEquals(2, recall.queries)
        assertEquals(5, recall.topK)
    }

    // -- Arguments are checked before the engine is called -------------------

    @Test
    fun badBuildAndRecallArgumentsAreRefused() {
        val one = listOf(floatArrayOf(1f, 0f))
        assertThrows(IllegalArgumentException::class.java) { runBlocking { docs.createVectorIndex("embedding", dimensions = 0) } }
        assertThrows(IllegalArgumentException::class.java) { runBlocking { docs.rebuildVectorIndex("embedding", batchSize = 0) } }
        assertThrows(IllegalArgumentException::class.java) { runBlocking { docs.rebuildVectorIndex("embedding", batchSize = 1025) } }
        assertThrows(IllegalArgumentException::class.java) { runBlocking { docs.stepVectorBuild("embedding", "id", batchSize = 0) } }
        assertThrows(IllegalArgumentException::class.java) { runBlocking { docs.measureVectorRecall("embedding", emptyList(), topK = 1) } }
        assertThrows(IllegalArgumentException::class.java) { runBlocking { docs.measureVectorRecall("embedding", one, topK = 0) } }
        assertThrows(IllegalArgumentException::class.java) {
            runBlocking { docs.measureVectorRecall("embedding", List(1001) { floatArrayOf(1f, 0f) }, topK = 1) }
        }
        assertThrows(IllegalArgumentException::class.java) { floatArrayOf().toJsonArray() }
        assertThrows(IllegalArgumentException::class.java) { floatArrayOf(1f, Float.NaN).toJsonArray() }
    }

    // -- Against the engine ---------------------------------------------------

    @Test
    fun aBuildCanBeDrivenAndCancelledByHand() =
        runTest {
            val begun = docs.beginVectorBuild("embedding", HnswOptions(m = 8, efConstruction = 32))
            assertEquals(VectorBuildState.Building, begun.state)

            val stepped = docs.stepVectorBuild("embedding", begun.id, batchSize = 4)
            assertTrue("a step makes progress: $stepped", stepped.processed in 1..20)

            val cancelled = docs.cancelVectorBuild("embedding", begun.id)
            assertEquals(VectorBuildState.Cancelled, cancelled.state)
            assertTrue(docs.vectorIndexStatus("embedding").build?.state != VectorBuildState.Building)
        }

    @Test
    fun scoreThresholdAndGroupingNarrowTheHits() =
        runTest {
            val query = floatArrayOf(1f, 0f)
            val strict = docs.searchVectors("embedding", query, topK = 10, options = VectorQueryOptions(scoreThreshold = 0.999f))
            assertEquals(listOf("d0"), strict.hits.map { it.document.title })

            // This query points just past d0 towards d1, so no two documents tie.
            val grouped =
                docs.searchVectors(
                    "embedding",
                    floatArrayOf(1f, 0.1f),
                    topK = 10,
                    options = VectorQueryOptions(mode = VectorSearchMode.Exact, groupBy = "kind", groupSize = 1),
                )
            assertEquals("every kind, once each", listOf("a", "b"), grouped.hits.map { it.document.kind })
            assertEquals("the best hit of each kind", listOf("d0", "d1"), grouped.hits.map { it.document.title })
        }

    @Test
    fun annSearchUsesTheGraphOnceItIsBuilt() =
        runTest {
            docs.rebuildVectorIndex("embedding", HnswOptions(m = 8, efConstruction = 32))
            val result =
                docs.searchVectors(
                    "embedding",
                    floatArrayOf(1f, 0f),
                    topK = 1,
                    options = VectorQueryOptions(mode = VectorSearchMode.Ann, efSearch = 32, oversampling = 4),
                )
            assertEquals("hnsw", result.execution.path)
            assertEquals("d0", result.hits.single().document.title)

            val recall =
                docs.measureVectorRecall(
                    "embedding",
                    listOf(floatArrayOf(1f, 0f)),
                    topK = 3,
                    filter = null,
                    options = VectorQueryOptions(efSearch = 32),
                )
            assertTrue("recall ${recall.recallAtK}", recall.recallAtK in 0.0..1.0)
            assertEquals(3, recall.topK)
        }
}
