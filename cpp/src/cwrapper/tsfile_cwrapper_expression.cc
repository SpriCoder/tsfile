/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * License); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */
#include <cstring>
#include <new>

#include "common/semantic_vector.h"
#include "cwrapper/tsfile_cwrapper.h"
#include "reader/tsfile_reader.h"

namespace {
using E = storage::Expression;

ExpressionLiteral string_literal(const char* value) {
    ExpressionLiteral literal{};
    literal.type = TS_DATATYPE_STRING;
    literal.value.string = value;
    literal.string_length = value ? std::strlen(value) : 0;
    return literal;
}

bool to_literal(const ExpressionLiteral* input, E::Literal& literal) {
    if (!input) return false;
    switch (input->type) {
        case TS_DATATYPE_BOOLEAN:
            literal = E::Literal::boolean(input->value.boolean);
            break;
        case TS_DATATYPE_INT64:
            literal = E::Literal::int64(input->value.integer);
            break;
        case TS_DATATYPE_DOUBLE:
            literal = E::Literal::float64(input->value.real);
            break;
        case TS_DATATYPE_STRING:
            if (!input->value.string) return false;
            literal = E::Literal::string(
                std::string(input->value.string, input->string_length));
            break;
        default:
            return false;
    }
    return true;
}

template <typename Build>
ERRNO make_expression(const char* column, ExpressionHandle* out, Build build) {
    if (!out) return common::E_INVALID_ARG;
    *out = nullptr;
    if (!column || !*column) return common::E_INVALID_ARG;
    try {
        auto expr = build();
        if (!expr || expr->type_ == storage::INVALID_EXPR)
            return common::E_INVALID_ARG;
        *out = expr.release();
        return common::E_OK;
    } catch (const std::bad_alloc&) {
        return common::E_OOM;
    } catch (...) {
        return common::E_INVALID_ARG;
    }
}

// Check before adopting either child. Binding and destruction recurse through
// the tree, so even an expression that is never queried must be safe to free.
bool fits_depth(const E* node, int remaining) {
    if (!node) return true;
    return remaining > 0 && fits_depth(node->left_, remaining - 1) &&
           fits_depth(node->right_, remaining - 1);
}

ExpressionHandle combine(storage::ExpressionType op, ExpressionHandle left,
                         ExpressionHandle right) {
    if (!left || left == right || (!right && op != storage::NOT))
        return nullptr;
    auto* lhs = static_cast<E*>(left);
    auto* rhs = static_cast<E*>(right);
    if (!fits_depth(lhs, TSFILE_MAX_EXPRESSION_DEPTH - 1) ||
        !fits_depth(rhs, TSFILE_MAX_EXPRESSION_DEPTH - 1))
        return nullptr;
    return new (std::nothrow) E(op, lhs, rhs);
}
}  // namespace

extern "C" {

ERRNO tsfile_expression_create(const char* column, ExpressionOp op,
                               const ExpressionLiteral* value,
                               ExpressionHandle* out) {
    return make_expression(column, out, [&]() -> E::Ptr {
        if (op == TS_OPERATOR_IS_NULL) return E::is_null(column);
        if (op == TS_OPERATOR_IS_NOT_NULL) return E::is_not_null(column);
        E::Literal literal;
        if (!to_literal(value, literal)) return nullptr;
        if (op == TS_OPERATOR_REGEXP || op == TS_OPERATOR_NOT_REGEXP) {
            if (literal.type != common::STRING) return nullptr;
            return E::regexp(column, std::move(literal.string_value),
                             op == TS_OPERATOR_NOT_REGEXP);
        }
        E::CompareOp comparison;
        switch (op) {
            case TS_OPERATOR_EQ:
                comparison = E::CompareOp::EQ;
                break;
            case TS_OPERATOR_NEQ:
                comparison = E::CompareOp::NE;
                break;
            case TS_OPERATOR_LT:
                comparison = E::CompareOp::LT;
                break;
            case TS_OPERATOR_LTEQ:
                comparison = E::CompareOp::LE;
                break;
            case TS_OPERATOR_GT:
                comparison = E::CompareOp::GT;
                break;
            case TS_OPERATOR_GTEQ:
                comparison = E::CompareOp::GE;
                break;
            default:
                return nullptr;
        }
        return E::compare(column, comparison, std::move(literal));
    });
}

ERRNO tsfile_expression_between(const char* column,
                                const ExpressionLiteral* lower,
                                const ExpressionLiteral* upper, bool is_not,
                                ExpressionHandle* out) {
    return make_expression(column, out, [&]() -> E::Ptr {
        E::Literal lo, hi;
        if (!to_literal(lower, lo) || !to_literal(upper, hi)) return nullptr;
        return E::between(column, std::move(lo), std::move(hi), is_not);
    });
}

ERRNO tsfile_expression_semantic_sim(const char* column,
                                     const float* query_vec, uint32_t dim,
                                     float threshold, ExpressionHandle* out) {
    return tsfile_expression_semantic_sim_ex(column, query_vec, dim, threshold,
                                             1.0f, out);
}

ERRNO tsfile_expression_semantic_sim_ex(const char* column,
                                        const float* query_vec, uint32_t dim,
                                        float threshold, float radius_scale,
                                        ExpressionHandle* out) {
    if (query_vec == nullptr || dim == 0 || dim > common::MMV1_MAX_DIM ||
        radius_scale < 0.0f) {
        if (out) *out = nullptr;
        return common::E_INVALID_ARG;
    }
    return make_expression(column, out, [&]() -> E::Ptr {
        std::vector<float> q(query_vec, query_vec + dim);
        return E::semantic_sim(column, std::move(q), threshold, radius_scale);
    });
}

void tsfile_reset_semantic_pruning_stats(void) {
    common::g_semantic_chunks_examined.store(0, std::memory_order_relaxed);
    common::g_semantic_chunks_pruned.store(0, std::memory_order_relaxed);
    common::g_semantic_pages_examined.store(0, std::memory_order_relaxed);
    common::g_semantic_pages_pruned.store(0, std::memory_order_relaxed);
    common::g_semantic_splits.store(0, std::memory_order_relaxed);
}

void tsfile_get_semantic_pruning_stats(TsFileSemanticPruningStats* out) {
    if (out == nullptr) return;
    out->chunks_examined =
        common::g_semantic_chunks_examined.load(std::memory_order_relaxed);
    out->chunks_pruned =
        common::g_semantic_chunks_pruned.load(std::memory_order_relaxed);
    out->pages_examined =
        common::g_semantic_pages_examined.load(std::memory_order_relaxed);
    out->pages_pruned =
        common::g_semantic_pages_pruned.load(std::memory_order_relaxed);
    out->semantic_splits =
        common::g_semantic_splits.load(std::memory_order_relaxed);
}

ERRNO tsfile_set_semantic_split_config(float threshold, uint32_t min_points,
                                       bool flush_on_split) {
    if (threshold < 0.0f) {
        return common::E_INVALID_ARG;
    }
    common::g_semantic_split_threshold.store(threshold,
                                             std::memory_order_relaxed);
    common::g_semantic_split_min_points.store(min_points > 0 ? min_points : 1,
                                              std::memory_order_relaxed);
    common::g_semantic_split_flush_chunk.store(flush_on_split,
                                               std::memory_order_relaxed);
    return common::E_OK;
}

ExpressionHandle tsfile_expression_and(ExpressionHandle left,
                                       ExpressionHandle right) {
    return combine(storage::AND_EXPR, left, right);
}

ExpressionHandle tsfile_expression_or(ExpressionHandle left,
                                      ExpressionHandle right) {
    return combine(storage::OR_EXPR, left, right);
}

ExpressionHandle tsfile_expression_not(ExpressionHandle child) {
    return combine(storage::NOT, child, nullptr);
}

void tsfile_expression_free(ExpressionHandle expression) {
    delete static_cast<E*>(expression);
}

#define DEFINE_TAG_FILTER_FACTORY(name, op)                                    \
    TagFilterHandle tsfile_tag_filter_##name(                                  \
        TsFileReader reader, const char* table_name, const char* column_name,  \
        const char* value) {                                                   \
        ERRNO error_code = common::E_OK;                                       \
        return tsfile_tag_filter_create(reader, table_name, column_name,       \
                                        value, TS_OPERATOR_##op, &error_code); \
    }

DEFINE_TAG_FILTER_FACTORY(eq, EQ)
DEFINE_TAG_FILTER_FACTORY(neq, NEQ)
DEFINE_TAG_FILTER_FACTORY(lt, LT)
DEFINE_TAG_FILTER_FACTORY(lteq, LTEQ)
DEFINE_TAG_FILTER_FACTORY(gt, GT)
DEFINE_TAG_FILTER_FACTORY(gteq, GTEQ)

#undef DEFINE_TAG_FILTER_FACTORY

ERRNO tsfile_tag_filter_create_checked(TsFileReader reader,
                                       const char* table_name,
                                       const char* column_name,
                                       const char* value, TagFilterOp op,
                                       TagFilterHandle* out_filter) {
    if (out_filter != nullptr) {
        *out_filter = nullptr;
    }
    if (reader == nullptr || table_name == nullptr || column_name == nullptr ||
        out_filter == nullptr ||
        (value == nullptr && op != TS_OPERATOR_IS_NULL &&
         op != TS_OPERATOR_IS_NOT_NULL)) {
        return common::E_INVALID_ARG;
    }
    try {
        auto* r = static_cast<storage::TsFileReader*>(reader);
        std::shared_ptr<storage::TableSchema> schema;
        const int ret = r->get_table_schema(table_name, schema);
        if (ret != common::E_OK) {
            return ret;
        }
        if (schema->find_id_column_order(column_name) < 0)
            return common::E_COLUMN_NOT_EXIST;
        const auto literal = string_literal(value);
        return tsfile_expression_create(column_name, op, &literal, out_filter);
    } catch (const std::bad_alloc&) {
        return common::E_OOM;
    } catch (...) {
        return common::E_FILE_READ_ERR;
    }
}

TagFilterHandle tsfile_tag_filter_create(TsFileReader reader,
                                         const char* table_name,
                                         const char* column_name,
                                         const char* value, TagFilterOp op,
                                         ERRNO* err_code) {
    if (err_code == nullptr) {
        return nullptr;
    }
    TagFilterHandle filter = nullptr;
    *err_code = tsfile_tag_filter_create_checked(
        reader, table_name, column_name, value, op, &filter);
    if (*err_code == common::E_TABLE_NOT_EXIST) {
        *err_code = common::E_INVALID_ARG;
    }
    return *err_code == common::E_OK ? filter : nullptr;
}

ERRNO tsfile_tag_filter_between_checked(TsFileReader reader,
                                        const char* table_name,
                                        const char* column_name,
                                        const char* lower, const char* upper,
                                        bool is_not,
                                        TagFilterHandle* out_filter) {
    if (out_filter != nullptr) {
        *out_filter = nullptr;
    }
    if (reader == nullptr || table_name == nullptr || column_name == nullptr ||
        lower == nullptr || upper == nullptr || out_filter == nullptr) {
        return common::E_INVALID_ARG;
    }
    try {
        auto* r = static_cast<storage::TsFileReader*>(reader);
        std::shared_ptr<storage::TableSchema> schema;
        const int ret = r->get_table_schema(table_name, schema);
        if (ret != common::E_OK) {
            return ret;
        }
        if (schema->find_id_column_order(column_name) < 0)
            return common::E_COLUMN_NOT_EXIST;
        const auto lo = string_literal(lower);
        const auto hi = string_literal(upper);
        return tsfile_expression_between(column_name, &lo, &hi, is_not,
                                         out_filter);
    } catch (const std::bad_alloc&) {
        return common::E_OOM;
    } catch (...) {
        return common::E_FILE_READ_ERR;
    }
}

TagFilterHandle tsfile_tag_filter_between(TsFileReader reader,
                                          const char* table_name,
                                          const char* column_name,
                                          const char* lower, const char* upper,
                                          bool is_not, ERRNO* err_code) {
    if (err_code == nullptr) {
        return nullptr;
    }
    TagFilterHandle filter = nullptr;
    *err_code = tsfile_tag_filter_between_checked(
        reader, table_name, column_name, lower, upper, is_not, &filter);
    if (*err_code == common::E_TABLE_NOT_EXIST) {
        *err_code = common::E_INVALID_ARG;
    }
    return *err_code == common::E_OK ? filter : nullptr;
}

TagFilterHandle tsfile_tag_filter_and(TagFilterHandle left,
                                      TagFilterHandle right) {
    return tsfile_expression_and(left, right);
}

TagFilterHandle tsfile_tag_filter_or(TagFilterHandle left,
                                     TagFilterHandle right) {
    return tsfile_expression_or(left, right);
}

TagFilterHandle tsfile_tag_filter_not(TagFilterHandle filter) {
    return tsfile_expression_not(filter);
}

void tsfile_tag_filter_free(TagFilterHandle filter) {
    tsfile_expression_free(filter);
}

}  // extern "C"
